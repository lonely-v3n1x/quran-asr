/*
 * Quran ASR Engine Implementation
 * Streaming CTC decoder for Arabic Quran recitation
 * Uses ONNX Runtime C API with zipformer2 int8 model
 *
 * Optimizations:
 * - Zero per-step heap allocations in the inference hot loop (persistent
 *   input/output name tables, persistent input `x` OrtValue, zero-copy
 *   arena OrtValue cache handoff between steps).
 * - Sliding-window audio compaction so long streams stay O(1) memory.
 * - Dynamic transcript buffer (no silent 4 KB truncation).
 * - Correct CTC blank-reset semantics (`last_token = BLANK_ID` on blank).
 * - Runtime-dispatched AVX2/FMA fbank + argmax.
 */

#define _POSIX_C_SOURCE 200809L

#include "quran_asr.h"
#include "fbank.h"
#include <onnxruntime_c_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_CACHE_TENSORS 256
#define MAX_INPUT_TENSORS 256
#define MAX_OUTPUT_TENSORS 256
#define INITIAL_TRANSCRIPT_CAP 4096
#define AUDIO_COMPACT_THRESHOLD 16384

static char g_init_error[256] = "";

static char* my_strdup(const char* s) {
    if (!s) return NULL;
    size_t len = strlen(s) + 1;
    char* copy = (char*)malloc(len);
    if (copy) memcpy(copy, s, len);
    return copy;
}

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Debug tracing: enabled only with QASR_DEBUG=1 so normal runs stay quiet. */
static int qasr_debug_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("QASR_DEBUG");
        cached = (v && *v && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return cached;
}
#define DBG(...) do { if (qasr_debug_enabled()) fprintf(stderr, __VA_ARGS__); } while (0)

typedef struct {
    const char* name;     /* points into asr->input_names[i] */
    const char* out_name; /* points into asr->output_names[j] */
    int64_t shape[6];
    int shape_len;
    size_t num_elements;
    void* init_data;      /* zeroed buffer used at step 0 / reset */
    int is_int64;
    int out_slot;         /* slot index in run_output_names[] */
} CacheTensor;

struct QuranAsr {
    /* ONNX Runtime */
    OrtEnv* env;
    OrtSession* session;
    OrtSessionOptions* session_options;
    OrtMemoryInfo* memory_info;
    OrtRunOptions* run_options;
    OrtAllocator* allocator;
    const OrtApi* api;

    /* Paths & error state */
    char* model_path;
    char* tokens_path;
    char last_error[256];

    /* Cached dump paths (avoid getenv() per inference step) */
    char* dump_lp_path;
    char* dump_fbank_path;
    char* dump_cache_path;

    /* Model metadata (allocated via ORT default allocator) */
    char* input_names[MAX_INPUT_TENSORS];
    int64_t input_shapes[MAX_INPUT_TENSORS][6];
    int input_shape_lens[MAX_INPUT_TENSORS];
    int input_types[MAX_INPUT_TENSORS];
    int num_inputs;

    char* output_names[MAX_OUTPUT_TENSORS];
    int num_outputs;

    /* Precomputed run feed/fetch wiring (zero per-step string ops) */
    CacheTensor caches[MAX_CACHE_TENSORS];
    int num_caches;
    const char* run_input_names[MAX_INPUT_TENSORS];
    OrtValue* run_input_vals[MAX_INPUT_TENSORS]; /* [0]=x_ort_val, [1..]=caches */
    int num_run_inputs;
    const char* run_output_names[MAX_OUTPUT_TENSORS];
    int num_run_outputs;
    OrtValue* x_ort_val;

    /* Fbank */
    Fbank fbank;
    QASR_ALIGN32 float fbank_buffer[FBANK_CHUNK_FRAMES][FBANK_BINS];

    /* Sliding-window audio buffer */
    float* audio_buf;
    int audio_len;
    int audio_cap;
    int64_t audio_base_sample;
    int64_t total_samples;

    /* Inference step counter */
    int inference_step;

    /* CTC decoding */
    char* vocab[MAX_TOKENS];
    char* transcript;
    size_t transcript_len;
    size_t transcript_cap;
    int last_token;

    /* Callbacks */
    QuranAsrPartialCb partial_cb;
    QuranAsrFinalCb final_cb;
    void* user_data;
    QuranAsrLogProbCb logprob_cb;
    void* logprob_user_data;

    /* Timing stats */
    double last_fbank_ms;
    double last_inference_ms;
};

static void set_error(QuranAsr* asr, const char* msg) {
    if (asr) {
        snprintf(asr->last_error, sizeof(asr->last_error), "%s", msg ? msg : "unknown error");
    }
    snprintf(g_init_error, sizeof(g_init_error), "%s", msg ? msg : "unknown error");
}

static OrtValue* create_ort_tensor(const int64_t* shape, int shape_len,
                                   void* data, int is_int64,
                                   OrtMemoryInfo* mi, const OrtApi* api,
                                   QuranAsr* asr) {
    OrtValue* value = NULL;
    size_t num_elements = 1;
    for (int i = 0; i < shape_len; i++) {
        if (shape[i] < 0) {
            set_error(asr, "negative tensor dimension");
            return NULL;
        }
        num_elements *= (size_t)shape[i];
    }
    size_t byte_len = num_elements * (is_int64 ? sizeof(int64_t) : sizeof(float));
    ONNXTensorElementDataType et = is_int64 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                                            : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    OrtStatus* status = api->CreateTensorWithDataAsOrtValue(
        mi, data, byte_len, shape, (size_t)shape_len, et, &value);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return NULL;
    }
    return value;
}

static bool load_tokens(QuranAsr* asr) {
    FILE* f = fopen(asr->tokens_path, "r");
    if (!f) {
        char buf[256];
        snprintf(buf, sizeof(buf), "failed to open tokens file: %.200s", asr->tokens_path);
        set_error(asr, buf);
        return false;
    }

    char line[256];
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ')) {
            line[--len] = '\0';
        }
        if (len == 0) continue;

        char* space = strrchr(line, ' ');
        if (!space) continue;
        *space = '\0';
        int id = atoi(space + 1);
        if (id >= 0 && id < MAX_TOKENS) {
            free(asr->vocab[id]);
            asr->vocab[id] = my_strdup(line);
        }
    }
    fclose(f);

    if (!asr->vocab[BLANK_ID]) {
        asr->vocab[BLANK_ID] = my_strdup("");
    }
    return true;
}

static bool query_model_io(QuranAsr* asr) {
    const OrtApi* api = asr->api;
    OrtSession* session = asr->session;

    OrtStatus* status = api->GetAllocatorWithDefaultOptions(&asr->allocator);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return false;
    }

    size_t num_inputs = 0;
    status = api->SessionGetInputCount(session, &num_inputs);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return false;
    }
    if (num_inputs > MAX_INPUT_TENSORS) {
        set_error(asr, "model exceeds MAX_INPUT_TENSORS");
        return false;
    }
    asr->num_inputs = (int)num_inputs;

    for (size_t i = 0; i < num_inputs; i++) {
        OrtTypeInfo* type_info = NULL;
        status = api->SessionGetInputTypeInfo(session, i, &type_info);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            return false;
        }

        const OrtTensorTypeAndShapeInfo* shape_info = NULL;
        status = api->CastTypeInfoToTensorInfo(type_info, &shape_info);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            api->ReleaseTypeInfo(type_info);
            return false;
        }

        char* name = NULL;
        status = api->SessionGetInputName(session, i, asr->allocator, &name);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            api->ReleaseTypeInfo(type_info);
            return false;
        }
        asr->input_names[i] = name;

        size_t num_dims = 0;
        status = api->GetDimensionsCount(shape_info, &num_dims);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            api->ReleaseTypeInfo(type_info);
            return false;
        }
        if (num_dims > 6) {
            api->ReleaseTypeInfo(type_info);
            set_error(asr, "input tensor rank exceeds 6");
            return false;
        }
        asr->input_shape_lens[i] = (int)num_dims;
        status = api->GetDimensions(shape_info, asr->input_shapes[i], num_dims);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            api->ReleaseTypeInfo(type_info);
            return false;
        }

        ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        status = api->GetTensorElementType(shape_info, &type);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            api->ReleaseTypeInfo(type_info);
            return false;
        }
        asr->input_types[i] = (int)type;

        api->ReleaseTypeInfo(type_info);
    }

    size_t num_outputs = 0;
    status = api->SessionGetOutputCount(session, &num_outputs);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return false;
    }
    if (num_outputs > MAX_OUTPUT_TENSORS) {
        set_error(asr, "model exceeds MAX_OUTPUT_TENSORS");
        return false;
    }
    asr->num_outputs = (int)num_outputs;

    for (size_t i = 0; i < num_outputs; i++) {
        char* name = NULL;
        status = api->SessionGetOutputName(session, i, asr->allocator, &name);
        if (status) {
            set_error(asr, api->GetErrorMessage(status));
            api->ReleaseStatus(status);
            return false;
        }
        asr->output_names[i] = name;
    }

    if (qasr_debug_enabled()) {
        DBG("=== Model Inputs (%d) ===\n", asr->num_inputs);
        for (int i = 0; i < asr->num_inputs; i++) {
            DBG("  [%d] %s: shape=[", i, asr->input_names[i]);
            for (int d = 0; d < asr->input_shape_lens[i]; d++) {
                DBG("%s%lld", d > 0 ? "," : "", (long long)asr->input_shapes[i][d]);
            }
            DBG("], type=%d\n", asr->input_types[i]);
        }
        DBG("=== Model Outputs (%d) ===\n", asr->num_outputs);
        for (int i = 0; i < asr->num_outputs; i++) {
            DBG("  [%d] %s\n", i, asr->output_names[i]);
        }
    }
    return true;
}

static void release_run_cache_values(QuranAsr* asr) {
    for (int i = 1; i < asr->num_run_inputs; i++) {
        if (asr->run_input_vals[i]) {
            asr->api->ReleaseValue(asr->run_input_vals[i]);
            asr->run_input_vals[i] = NULL;
        }
    }
}

static bool init_wiring_and_caches(QuranAsr* asr) {
    /* Input 0 is always "x" */
    int64_t x_shape[3] = {1, FBANK_CHUNK_FRAMES, FBANK_BINS};
    asr->x_ort_val = create_ort_tensor(x_shape, 3, &asr->fbank_buffer[0][0],
                                       0, asr->memory_info, asr->api, asr);
    if (!asr->x_ort_val) return false;

    asr->run_input_names[0] = "x";
    asr->run_input_vals[0] = asr->x_ort_val;
    asr->num_run_inputs = 1;

    asr->run_output_names[0] = "log_probs";
    asr->num_run_outputs = 1;
    asr->num_caches = 0;

    char new_name[256];
    for (int i = 0; i < asr->num_inputs; i++) {
        const char* name = asr->input_names[i];
        if (!name || strcmp(name, "x") == 0) continue;
        if (asr->num_caches >= MAX_CACHE_TENSORS) {
            set_error(asr, "model exceeds MAX_CACHE_TENSORS");
            return false;
        }

        CacheTensor* ct = &asr->caches[asr->num_caches];
        memset(ct, 0, sizeof(*ct));
        ct->name = name;
        ct->shape_len = asr->input_shape_lens[i];
        ct->is_int64 = (asr->input_types[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        ct->out_slot = -1;

        size_t numel = 1;
        for (int d = 0; d < ct->shape_len; d++) {
            int64_t dim = asr->input_shapes[i][d];
            if (dim <= 0) dim = 1;
            ct->shape[d] = dim;
            numel *= (size_t)dim;
        }
        ct->num_elements = numel;
        ct->init_data = calloc(numel, ct->is_int64 ? sizeof(int64_t) : sizeof(float));
        if (!ct->init_data) {
            set_error(asr, "out of memory allocating cache");
            return false;
        }

        snprintf(new_name, sizeof(new_name), "new_%s", name);
        for (int j = 0; j < asr->num_outputs; j++) {
            if (asr->output_names[j] && strcmp(asr->output_names[j], new_name) == 0) {
                ct->out_name = asr->output_names[j];
                ct->out_slot = asr->num_run_outputs;
                asr->run_output_names[asr->num_run_outputs++] = ct->out_name;
                break;
            }
        }

        OrtValue* val = create_ort_tensor(ct->shape, ct->shape_len, ct->init_data,
                                          ct->is_int64, asr->memory_info, asr->api, asr);
        if (!val) return false;

        int run_idx = asr->num_run_inputs++;
        asr->run_input_names[run_idx] = name;
        asr->run_input_vals[run_idx] = val;
        asr->num_caches++;
    }
    return true;
}

static bool reset_cache_values(QuranAsr* asr) {
    release_run_cache_values(asr);
    for (int ci = 0; ci < asr->num_caches; ci++) {
        CacheTensor* ct = &asr->caches[ci];
        OrtValue* val = create_ort_tensor(ct->shape, ct->shape_len, ct->init_data,
                                          ct->is_int64, asr->memory_info, asr->api, asr);
        if (!val) return false;
        asr->run_input_vals[1 + ci] = val;
    }
    return true;
}

static void free_caches(QuranAsr* asr) {
    release_run_cache_values(asr);
    for (int i = 0; i < asr->num_caches; i++) {
        free(asr->caches[i].init_data);
        asr->caches[i].init_data = NULL;
    }
    asr->num_caches = 0;
    asr->num_run_inputs = 0;
    asr->num_run_outputs = 0;
}

/* qasr_ctc_decode_frames is implemented in src/ctc.c */

static void dump_fbank_step(const QuranAsr* asr) {
    if (!asr->dump_fbank_path) return;
    FILE* ff = fopen(asr->dump_fbank_path, "a");
    if (!ff) return;
    fprintf(ff, "STEP %d\n", asr->inference_step);
    for (int t = 0; t < FBANK_CHUNK_FRAMES; t++) {
        for (int b = 0; b < FBANK_BINS; b++) {
            fprintf(ff, "%s%.9g", b ? " " : "", asr->fbank_buffer[t][b]);
        }
        fprintf(ff, "\n");
    }
    fclose(ff);
}

static void dump_lp_step(const QuranAsr* asr, const float* lp_data,
                         int T_out, int vocab_size) {
    if (!asr->dump_lp_path) return;
    FILE* df = fopen(asr->dump_lp_path, "a");
    if (!df) return;
    fprintf(df, "STEP %d T %d V %d\n", asr->inference_step, T_out, vocab_size);
    for (int t = 0; t < T_out; t++) {
        const float* row = lp_data + (size_t)t * (size_t)vocab_size;
        for (int v = 0; v < vocab_size; v++) {
            fprintf(df, "%s%.9g", v ? " " : "", row[v]);
        }
        fprintf(df, "\n");
    }
    fclose(df);
}

static void dump_cache_step(const QuranAsr* asr) {
    if (!asr->dump_cache_path) return;
    FILE* cf = fopen(asr->dump_cache_path, "a");
    if (!cf) return;
    const OrtApi* api = asr->api;

    for (int ci = 0; ci < asr->num_caches; ci++) {
        const CacheTensor* ct = &asr->caches[ci];
        OrtValue* val = asr->run_input_vals[1 + ci];
        if (!val) continue;

        OrtTensorTypeAndShapeInfo* info = NULL;
        OrtStatus* st = api->GetTensorTypeAndShape(val, &info);
        if (st) { api->ReleaseStatus(st); continue; }
        int64_t shp[6] = {0};
        size_t nd = 0;
        st = api->GetDimensionsCount(info, &nd);
        if (st) { api->ReleaseStatus(st); api->ReleaseTensorTypeAndShapeInfo(info); continue; }
        if (nd > 6) nd = 6;
        st = api->GetDimensions(info, shp, nd);
        api->ReleaseTensorTypeAndShapeInfo(info);
        if (st) { api->ReleaseStatus(st); continue; }

        size_t numel = 1;
        for (size_t d = 0; d < nd; d++) numel *= (size_t)(shp[d] > 0 ? shp[d] : 1);

        double sum = 0.0, sq = 0.0;
        if (ct->is_int64) {
            int64_t* p = NULL;
            st = api->GetTensorMutableData(val, (void**)&p);
            if (st) { api->ReleaseStatus(st); continue; }
            for (size_t i = 0; i < numel; i++) {
                double v = (double)p[i];
                sum += v;
                sq += v * v;
            }
        } else {
            float* p = NULL;
            st = api->GetTensorMutableData(val, (void**)&p);
            if (st) { api->ReleaseStatus(st); continue; }
            for (size_t i = 0; i < numel; i++) {
                double v = (double)p[i];
                sum += v;
                sq += v * v;
            }
        }

        fprintf(cf, "CSTEP %d %s %s %zu [", asr->inference_step, ct->name,
                ct->is_int64 ? "int64" : "float", numel);
        for (size_t d = 0; d < nd; d++) {
            fprintf(cf, "%s%lld", d ? "," : "", (long long)shp[d]);
        }
        fprintf(cf, "] %.17g %.17g\n", sum, sq);
    }
    fclose(cf);
}

static bool run_step_inference_and_decode(QuranAsr* asr) {
    const OrtApi* api = asr->api;
    OrtValue* output_values[MAX_OUTPUT_TENSORS];
    for (int i = 0; i < asr->num_run_outputs; i++) {
        output_values[i] = NULL;
    }

    double t0 = monotonic_ms();
    OrtStatus* status = api->Run(
        asr->session, asr->run_options,
        asr->run_input_names, (const OrtValue* const*)asr->run_input_vals,
        (size_t)asr->num_run_inputs,
        asr->run_output_names, (size_t)asr->num_run_outputs,
        output_values);

    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        for (int i = 0; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }

    if (!output_values[0]) {
        set_error(asr, "missing log_probs output");
        for (int i = 1; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }

    OrtTensorTypeAndShapeInfo* out_info = NULL;
    status = api->GetTensorTypeAndShape(output_values[0], &out_info);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        for (int i = 0; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }
    int64_t out_shape[4] = {0};
    size_t out_dims = 0;
    status = api->GetDimensionsCount(out_info, &out_dims);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        api->ReleaseTensorTypeAndShapeInfo(out_info);
        for (int i = 0; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }
    if (out_dims > 4) out_dims = 4;
    status = api->GetDimensions(out_info, out_shape, out_dims);
    api->ReleaseTensorTypeAndShapeInfo(out_info);
    if (status) {
        set_error(asr, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        for (int i = 0; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }

    int T_out = (out_dims >= 2) ? (int)out_shape[1] : 0;
    int vocab_size = (out_dims >= 3) ? (int)out_shape[2] : 0;
    if (T_out <= 0 || vocab_size <= 0) {
        set_error(asr, "invalid log_probs shape");
        for (int i = 0; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }

    float* lp_data = NULL;
    status = api->GetTensorMutableData(output_values[0], (void**)&lp_data);
    if (status || !lp_data) {
        set_error(asr, status ? api->GetErrorMessage(status) : "null log_probs tensor");
        if (status) api->ReleaseStatus(status);
        for (int i = 0; i < asr->num_run_outputs; i++) {
            if (output_values[i]) api->ReleaseValue(output_values[i]);
        }
        return false;
    }

    dump_lp_step(asr, lp_data, T_out, vocab_size);
    if (asr->logprob_cb) {
        asr->logprob_cb(lp_data, T_out, vocab_size, asr->inference_step,
                        asr->logprob_user_data);
    }

    /* Zero-copy cache handoff: transfer ownership of new_* OrtValues directly
     * into run_input_vals[1..] and release previous step's OrtValues. */
    for (int ci = 0; ci < asr->num_caches; ci++) {
        int slot = asr->caches[ci].out_slot;
        if (slot > 0 && slot < asr->num_run_outputs && output_values[slot]) {
            if (asr->run_input_vals[1 + ci]) {
                api->ReleaseValue(asr->run_input_vals[1 + ci]);
            }
            asr->run_input_vals[1 + ci] = output_values[slot];
            output_values[slot] = NULL;
        }
    }

    dump_cache_step(asr);

    float confidence = 0.0f;
    bool ok = qasr_ctc_decode_frames(
        lp_data, T_out, vocab_size, BLANK_ID, asr->fbank.use_avx2,
        &asr->last_token, asr->vocab,
        &asr->transcript, &asr->transcript_len, &asr->transcript_cap,
        &confidence);

    asr->last_inference_ms = monotonic_ms() - t0;

    /* Release log_probs and any un-transferred outputs */
    for (int i = 0; i < asr->num_run_outputs; i++) {
        if (output_values[i]) {
            api->ReleaseValue(output_values[i]);
            output_values[i] = NULL;
        }
    }

    if (!ok) {
        set_error(asr, "transcript buffer reallocation failed");
        return false;
    }

    if (asr->partial_cb) {
        asr->partial_cb(asr->transcript, confidence, asr->user_data);
    }

    asr->inference_step++;
    return true;
}

static bool append_audio(QuranAsr* asr, const float* samples, int count) {
    if (asr->audio_len + count > asr->audio_cap) {
        int new_cap = (asr->audio_cap == 0) ? 32768 : asr->audio_cap * 2;
        while (asr->audio_len + count > new_cap) new_cap *= 2;
        float* grown = (float*)realloc(asr->audio_buf, (size_t)new_cap * sizeof(float));
        if (!grown) return false;
        asr->audio_buf = grown;
        asr->audio_cap = new_cap;
    }
    memcpy(asr->audio_buf + asr->audio_len, samples, (size_t)count * sizeof(float));
    asr->audio_len += count;
    asr->total_samples += count;
    return true;
}

static void compact_audio(QuranAsr* asr) {
    const int left_pad = FBANK_FRAME_LEN / 2 - FBANK_FRAME_SHIFT / 2; /* 120 */
    int64_t keep_abs = (int64_t)asr->inference_step * T_ADVANCE * FBANK_FRAME_SHIFT - left_pad;
    if (keep_abs <= asr->audio_base_sample + AUDIO_COMPACT_THRESHOLD) {
        return;
    }
    int64_t drop = keep_abs - asr->audio_base_sample;
    if (drop <= 0) return;
    if (drop >= asr->audio_len) {
        asr->audio_base_sample += asr->audio_len;
        asr->audio_len = 0;
        return;
    }
    int remain = asr->audio_len - (int)drop;
    memmove(asr->audio_buf, asr->audio_buf + drop, (size_t)remain * sizeof(float));
    asr->audio_len = remain;
    asr->audio_base_sample += drop;
}

/* ============================================================
 * Public API
 * ============================================================ */

QuranAsr* quran_asr_init(const char* model_path, const char* tokens_path) {
    QuranAsrConfig cfg = {
        .model_path = model_path,
        .tokens_path = tokens_path,
        .intra_op_threads = 1,
        .inter_op_threads = 1,
    };
    return quran_asr_init_ex(&cfg);
}

QuranAsr* quran_asr_init_ex(const QuranAsrConfig* cfg) {
    g_init_error[0] = '\0';
    if (!cfg || !cfg->model_path || !cfg->tokens_path) {
        set_error(NULL, "invalid configuration: model_path and tokens_path required");
        return NULL;
    }

    QuranAsr* asr = NULL;
    if (posix_memalign((void**)&asr, 32, sizeof(QuranAsr)) != 0 || !asr) {
        set_error(NULL, "out of memory");
        return NULL;
    }
    memset(asr, 0, sizeof(QuranAsr));

    asr->model_path = my_strdup(cfg->model_path);
    asr->tokens_path = my_strdup(cfg->tokens_path);
    asr->transcript_cap = INITIAL_TRANSCRIPT_CAP;
    asr->transcript = (char*)malloc(asr->transcript_cap);
    if (!asr->model_path || !asr->tokens_path || !asr->transcript) {
        set_error(asr, "out of memory");
        goto error;
    }
    asr->transcript[0] = '\0';
    asr->last_token = -1;

    const char* env_lp = getenv("QASR_DUMP_LP");
    const char* env_fb = getenv("QASR_DUMP_FBANK");
    const char* env_ca = getenv("QASR_DUMP_CACHE");
    if (env_lp && *env_lp) asr->dump_lp_path = my_strdup(env_lp);
    if (env_fb && *env_fb) asr->dump_fbank_path = my_strdup(env_fb);
    if (env_ca && *env_ca) asr->dump_cache_path = my_strdup(env_ca);

    asr->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!asr->api) {
        set_error(asr, "failed to get ONNX Runtime API");
        goto error;
    }

    OrtStatus* status = asr->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "quran-asr", &asr->env);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    status = asr->api->CreateSessionOptions(&asr->session_options);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    status = asr->api->SetSessionGraphOptimizationLevel(asr->session_options, ORT_ENABLE_ALL);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    int intra = cfg->intra_op_threads > 0 ? cfg->intra_op_threads : 1;
    int inter = cfg->inter_op_threads > 0 ? cfg->inter_op_threads : 1;
    status = asr->api->SetIntraOpNumThreads(asr->session_options, intra);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }
    status = asr->api->SetInterOpNumThreads(asr->session_options, inter);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    /* CPU is the default provider; ORT >= 1.21 no longer accepts it by name. */
    {
        char** providers = NULL;
        int provider_count = 0;
        int has_cpu = 0;
        status = asr->api->GetAvailableProviders(&providers, &provider_count);
        if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }
        for (int i = 0; i < provider_count; i++) {
            if (strcmp(providers[i], "CPUExecutionProvider") == 0) has_cpu = 1;
        }
        OrtStatus* rel = asr->api->ReleaseAvailableProviders(providers, provider_count);
        if (rel) (void)asr->api->ReleaseStatus(rel);
        if (has_cpu) {
            /* Best effort: some builds list CPU but reject it by name; CPU is
             * the default provider either way, so a rejection is not fatal. */
            status = asr->api->SessionOptionsAppendExecutionProvider(
                asr->session_options, "CPUExecutionProvider", NULL, NULL, 0);
            if (status) (void)asr->api->ReleaseStatus(status);
        }
    }

    status = asr->api->CreateSession(asr->env, cfg->model_path, asr->session_options, &asr->session);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    status = asr->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &asr->memory_info);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    status = asr->api->CreateRunOptions(&asr->run_options);
    if (status) { set_error(asr, asr->api->GetErrorMessage(status)); asr->api->ReleaseStatus(status); goto error; }

    if (!query_model_io(asr)) goto error;
    if (!init_wiring_and_caches(asr)) goto error;
    if (!load_tokens(asr)) goto error;

    fbank_init(&asr->fbank);
    return asr;

error:
    quran_asr_free(asr);
    return NULL;
}

void quran_asr_free(QuranAsr* asr) {
    if (!asr) return;

    free_caches(asr);

    if (asr->x_ort_val && asr->api) {
        asr->api->ReleaseValue(asr->x_ort_val);
        asr->x_ort_val = NULL;
    }
    if (asr->allocator) {
        for (int i = 0; i < asr->num_inputs; i++) {
            if (asr->input_names[i]) {
                asr->allocator->Free(asr->allocator, asr->input_names[i]);
                asr->input_names[i] = NULL;
            }
        }
        for (int i = 0; i < asr->num_outputs; i++) {
            if (asr->output_names[i]) {
                asr->allocator->Free(asr->allocator, asr->output_names[i]);
                asr->output_names[i] = NULL;
            }
        }
    }

    if (asr->api) {
        if (asr->run_options) asr->api->ReleaseRunOptions(asr->run_options);
        if (asr->memory_info) asr->api->ReleaseMemoryInfo(asr->memory_info);
        if (asr->session) asr->api->ReleaseSession(asr->session);
        if (asr->session_options) asr->api->ReleaseSessionOptions(asr->session_options);
        if (asr->env) asr->api->ReleaseEnv(asr->env);
    }

    free(asr->audio_buf);
    free(asr->transcript);
    free(asr->model_path);
    free(asr->tokens_path);
    free(asr->dump_lp_path);
    free(asr->dump_fbank_path);
    free(asr->dump_cache_path);
    for (int i = 0; i < MAX_TOKENS; i++) free(asr->vocab[i]);
    free(asr);
}

bool quran_asr_process(QuranAsr* asr, const float* samples, int count) {
    if (!asr || !samples || count <= 0) return false;

    if (!append_audio(asr, samples, count)) {
        set_error(asr, "audio buffer reallocation failed");
        return false;
    }

    bool ran_any = false;
    for (;;) {
        int64_t needed_samples =
            (int64_t)asr->inference_step * T_ADVANCE * FBANK_FRAME_SHIFT + FBANK_CHUNK_SAMPLES;
        if (asr->total_samples < needed_samples) {
            break;
        }

        double fb_t0 = monotonic_ms();
        fbank_compute_frames_offset(&asr->fbank, asr->audio_buf, asr->audio_len,
                                    asr->audio_base_sample,
                                    asr->inference_step * T_ADVANCE,
                                    FBANK_CHUNK_FRAMES, false,
                                    &asr->fbank_buffer[0][0]);
        asr->last_fbank_ms = monotonic_ms() - fb_t0;

        dump_fbank_step(asr);

        if (!run_step_inference_and_decode(asr)) {
            return ran_any;
        }

        ran_any = true;
        compact_audio(asr);
    }

    return ran_any;
}

bool quran_asr_flush(QuranAsr* asr) {
    if (!asr) return false;

    bool flushed_step = false;
    int64_t step_start = (int64_t)asr->inference_step * T_ADVANCE * FBANK_FRAME_SHIFT;

    if (asr->total_samples > step_start && asr->audio_len > 0) {
        double fb_t0 = monotonic_ms();
        fbank_compute_frames_offset(&asr->fbank, asr->audio_buf, asr->audio_len,
                                    asr->audio_base_sample,
                                    asr->inference_step * T_ADVANCE,
                                    FBANK_CHUNK_FRAMES, true,
                                    &asr->fbank_buffer[0][0]);
        asr->last_fbank_ms = monotonic_ms() - fb_t0;

        dump_fbank_step(asr);
        if (run_step_inference_and_decode(asr)) {
            flushed_step = true;
        }
    }

    if (asr->final_cb) {
        asr->final_cb(asr->transcript, asr->user_data);
    }
    return flushed_step;
}

void quran_asr_set_partial_cb(QuranAsr* asr, QuranAsrPartialCb cb, void* user_data) {
    if (asr) {
        asr->partial_cb = cb;
        asr->user_data = user_data;
    }
}

void quran_asr_set_final_cb(QuranAsr* asr, QuranAsrFinalCb cb, void* user_data) {
    if (asr) {
        asr->final_cb = cb;
        asr->user_data = user_data;
    }
}

void quran_asr_set_logprob_cb(QuranAsr* asr, QuranAsrLogProbCb cb, void* user_data) {
    if (asr) {
        asr->logprob_cb = cb;
        asr->logprob_user_data = user_data;
    }
}

void quran_asr_reset(QuranAsr* asr) {
    if (!asr) return;
    asr->transcript_len = 0;
    if (asr->transcript) asr->transcript[0] = '\0';
    asr->last_token = -1;
    asr->audio_len = 0;
    asr->audio_base_sample = 0;
    asr->total_samples = 0;
    asr->inference_step = 0;
    asr->last_fbank_ms = 0.0;
    asr->last_inference_ms = 0.0;
    asr->last_error[0] = '\0';
    reset_cache_values(asr);
}

const char* quran_asr_get_transcript(const QuranAsr* asr) {
    return (asr && asr->transcript) ? asr->transcript : "";
}

int quran_asr_get_step_count(const QuranAsr* asr) {
    return asr ? asr->inference_step : 0;
}

int quran_asr_get_audio_len(const QuranAsr* asr) {
    if (!asr) return 0;
    return (asr->total_samples > 2147483647LL) ? 2147483647 : (int)asr->total_samples;
}

int64_t quran_asr_get_total_samples(const QuranAsr* asr) {
    return asr ? asr->total_samples : 0;
}

double quran_asr_get_last_fbank_ms(const QuranAsr* asr) {
    return asr ? asr->last_fbank_ms : 0.0;
}

double quran_asr_get_last_inference_ms(const QuranAsr* asr) {
    return asr ? asr->last_inference_ms : 0.0;
}

const char* quran_asr_last_error(const QuranAsr* asr) {
    if (!asr) return g_init_error;
    return asr->last_error[0] ? asr->last_error : "";
}

const char* quran_asr_version(void) {
    return QURAN_ASR_VERSION;
}
