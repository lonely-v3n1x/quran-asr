/*
 * Quran ASR Engine Implementation
 * Streaming CTC decoder for Arabic Quran recitation
 * Uses ONNX Runtime C API with zipformer2 int8 model
 */

#include "quran_asr.h"
#include "fbank.h"
#include <onnxruntime_c_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* strdup is POSIX, not C99 - provide our own */
static char* my_strdup(const char* s) {
    if (!s) return NULL;
    size_t len = strlen(s) + 1;
    char* copy = (char*)malloc(len);
    if (copy) memcpy(copy, s, len);
    return copy;
}

/* Debug tracing: enabled only with QASR_DEBUG=1 so normal runs stay quiet. */
static int qasr_debug_enabled(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("QASR_DEBUG") ? 1 : 0;
    return cached;
}
#define DBG(...) do { if (qasr_debug_enabled()) fprintf(stderr, __VA_ARGS__); } while (0)

/* Layer cache tensor counts */
#define NUM_LAYERS 16
#define CACHES_PER_LAYER 4  /* key, nonlin_attn, val1, val2, conv1, conv2 = actually 6 */
#define MAX_CACHE_TENSORS 100
#define MAX_INPUT_TENSORS 100
#define MAX_OUTPUT_TENSORS 100

/* Cache tensor info - dynamic shapes resolved at runtime */
typedef struct {
    const char* name;
    int64_t shape[5];
    int shape_len;
    size_t num_elements;
    void* data;
    int is_int64;
} CacheTensor;

/* Engine state */
struct QuranAsr {
    /* ONNX Runtime */
    OrtEnv* env;
    OrtSession* session;
    OrtSessionOptions* session_options;
    OrtMemoryInfo* memory_info;
    OrtRunOptions* run_options;
    const OrtApi* api;
    
    /* Model metadata */
    char* model_path;
    char* tokens_path;
    char last_error[256];
    
    /* Input/Output name arrays */
    char* input_names[MAX_INPUT_TENSORS];
    int64_t input_shapes[MAX_INPUT_TENSORS][5];
    int input_shape_lens[MAX_INPUT_TENSORS];
    int input_types[MAX_INPUT_TENSORS];  /* ONNX_TENSOR_ELEMENT_DATA_TYPE */
    int num_inputs;
    
    char* output_names[MAX_OUTPUT_TENSORS];
    int num_outputs;
    
    /* Cache tensors (persistent across steps) */
    CacheTensor caches[MAX_CACHE_TENSORS];
    int num_caches;
    
    /* Fbank */
    Fbank fbank;
    float fbank_buffer[FBANK_CHUNK_FRAMES][FBANK_BINS];
    
    /* Audio buffering: keep ALL samples for correct sliding-window fbank
     * matching torchaudio (which processes entire file, then slides by 48 frames).
     * For inference step N (0-indexed), we need samples [N*7680 - 120, N*7680 + 9879]
     * (10000 samples). Step 0 uses [0, 9999] with reflection at start. */
    float* all_audio;
    int all_audio_len;
    int all_audio_cap;
    
    /* Inference step counter */
    int inference_step;
    
    /* CTC decoding */
    char* vocab[MAX_TOKENS];
    char transcript[4096];
    int transcript_len;
    int last_token;
    
    /* Callbacks */
    QuranAsrPartialCb partial_cb;
    QuranAsrFinalCb final_cb;
    void* user_data;
    
    /* Stats */
    double last_inference_ms;
};

/* Forward declarations */
static bool load_tokens(QuranAsr* asr);
static void query_model_io(QuranAsr* asr);
static void init_caches(QuranAsr* asr);
static void free_caches(QuranAsr* asr);
static bool run_inference(QuranAsr* asr, float* log_probs_out, int* log_probs_len, int* vocab_size_out);
static void greedy_decode_step(QuranAsr* asr, const float* log_probs, int T, int vocab_size);
static OrtValue* create_ort_tensor_float(const int64_t* shape, int shape_len, const float* data, OrtMemoryInfo* mi, const OrtApi* api);
static OrtValue* create_ort_tensor_int64(const int64_t* shape, int shape_len, const int64_t* data, OrtMemoryInfo* mi, const OrtApi* api);
static void destroy_ort_value(OrtValue* value, const OrtApi* api);

/* ============================================================
 * Public API
 * ============================================================ */

QuranAsr* quran_asr_init(const char* model_path, const char* tokens_path) {
    QuranAsr* asr = (QuranAsr*)calloc(1, sizeof(QuranAsr));
    if (!asr) return NULL;
    
    asr->model_path = my_strdup(model_path);
    asr->tokens_path = my_strdup(tokens_path);
    asr->last_error[0] = '\0';
    if (!asr->model_path || !asr->tokens_path) {
        snprintf(asr->last_error, sizeof(asr->last_error), "out of memory");
        goto error;
    }
    asr->last_token = -1;
    
    /* Get ONNX Runtime API */
    asr->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!asr->api) {
        fprintf(stderr, "Failed to get ONNX Runtime API\n");
        goto error;
    }
    
    /* Create ONNX Runtime environment */
    OrtStatus* status = asr->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "quran-asr", &asr->env);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    status = asr->api->CreateSessionOptions(&asr->session_options);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    status = asr->api->SetSessionGraphOptimizationLevel(asr->session_options, ORT_ENABLE_ALL);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    /* Register CPU execution provider explicitly (default EP, but deterministic) */
    status = asr->api->SessionOptionsAppendExecutionProvider(asr->session_options, "CPUExecutionProvider", NULL, NULL, 0);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    /* Create session */
    status = asr->api->CreateSession(asr->env, model_path, asr->session_options, &asr->session);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    /* Create memory info (CPU) */
    status = asr->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &asr->memory_info);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    /* Create run options */
    status = asr->api->CreateRunOptions(&asr->run_options);
    if (status) { asr->api->ReleaseStatus(status); goto error; }
    
    /* Query model I/O */
    query_model_io(asr);
    
    /* Initialize caches */
    init_caches(asr);
    
    /* Load tokens */
    if (!load_tokens(asr)) goto error;
    
    /* Initialize fbank */
    fbank_init(&asr->fbank);
    
    return asr;

error:
    quran_asr_free(asr);
    return NULL;
}

void quran_asr_free(QuranAsr* asr) {
    if (!asr) return;
    
    free_caches(asr);
    
    if (asr->run_options) asr->api->ReleaseRunOptions(asr->run_options);
    if (asr->memory_info) asr->api->ReleaseMemoryInfo(asr->memory_info);
    if (asr->session) asr->api->ReleaseSession(asr->session);
    if (asr->session_options) asr->api->ReleaseSessionOptions(asr->session_options);
    if (asr->env) asr->api->ReleaseEnv(asr->env);
    
    if (asr->all_audio) free(asr->all_audio);

    free(asr->model_path);
    free(asr->tokens_path);
    
    for (int i = 0; i < asr->num_inputs; i++) free(asr->input_names[i]);
    for (int i = 0; i < asr->num_outputs; i++) free(asr->output_names[i]);
    for (int i = 0; i < MAX_TOKENS; i++) free(asr->vocab[i]);
    
    free(asr);
}

/* Query model input/output names, shapes, and types */
static void query_model_io(QuranAsr* asr) {
    const OrtApi* api = asr->api;
    OrtSession* session = asr->session;
    
    /* Get default allocator for name allocation */
    OrtAllocator* allocator;
    OrtStatus* status = api->GetAllocatorWithDefaultOptions(&allocator);
    if (status) {
        api->ReleaseStatus(status);
        fprintf(stderr, "Failed to get default allocator\n");
        return;
    }
    
    /* Count inputs */
    size_t num_inputs;
    api->SessionGetInputCount(session, &num_inputs);
    asr->num_inputs = (int)num_inputs;
    
    for (size_t i = 0; i < num_inputs; i++) {
        OrtTypeInfo* type_info;
        api->SessionGetInputTypeInfo(session, i, &type_info);
        
        const OrtTensorTypeAndShapeInfo* shape_info;
        api->CastTypeInfoToTensorInfo(type_info, &shape_info);
        
        /* Get name */
        char* name;
        status = api->SessionGetInputName(session, i, allocator, &name);
        if (status) { api->ReleaseStatus(status); continue; }
        asr->input_names[i] = name;
        
        /* Get shape */
        size_t num_dims;
        api->GetDimensionsCount(shape_info, &num_dims);
        asr->input_shape_lens[i] = (int)num_dims;
        int64_t dims[5];
        api->GetDimensions(shape_info, dims, num_dims);
        for (int d = 0; d < (int)num_dims; d++) {
            asr->input_shapes[i][d] = dims[d];
        }
        
        /* Get type */
        ONNXTensorElementDataType type;
        api->GetTensorElementType(shape_info, &type);
        asr->input_types[i] = (int)type;
        
        /* shape_info is owned by type_info, do NOT release it separately */
        api->ReleaseTypeInfo(type_info);
    }
    
    /* Count outputs */
    size_t num_outputs;
    api->SessionGetOutputCount(session, &num_outputs);
    asr->num_outputs = (int)num_outputs;
    
    for (size_t i = 0; i < num_outputs; i++) {
        char* name;
        status = api->SessionGetOutputName(session, i, allocator, &name);
        if (status) { api->ReleaseStatus(status); continue; }
        asr->output_names[i] = name;
    }
    
    /* Debug: print I/O */
    fprintf(stderr, "=== Model Inputs (%d) ===\n", asr->num_inputs);
    for (int i = 0; i < asr->num_inputs; i++) {
        fprintf(stderr, "  [%d] %s: shape=[", i, asr->input_names[i]);
        for (int d = 0; d < asr->input_shape_lens[i]; d++) {
            fprintf(stderr, "%s%lld", d > 0 ? "," : "", (long long)asr->input_shapes[i][d]);
        }
        fprintf(stderr, "], type=%d\n", asr->input_types[i]);
    }
    fprintf(stderr, "=== Model Outputs (%d) ===\n", asr->num_outputs);
    for (int i = 0; i < asr->num_outputs; i++) {
        fprintf(stderr, "  [%d] %s\n", i, asr->output_names[i]);
    }
}

/* Initialize cache tensors from model input shapes */
static void init_caches(QuranAsr* asr) {
    (void)asr->api;  /* not used here, but keep for consistency */
    
    for (int i = 0; i < asr->num_inputs; i++) {
        const char* name = asr->input_names[i];
        CacheTensor* ct = &asr->caches[asr->num_caches];
        
        ct->name = name;
        ct->shape_len = asr->input_shape_lens[i];
        ct->is_int64 = (asr->input_types[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        
        /* Copy shape, resolving dynamic dims ('N' = 1, others = as declared) */
        size_t numel = 1;
        for (int d = 0; d < ct->shape_len; d++) {
            int64_t dim = asr->input_shapes[i][d];
            if (dim <= 0) dim = 1;  /* dynamic dim -> 1 */
            ct->shape[d] = dim;
            numel *= dim;
        }
        ct->num_elements = numel;
        
        if (ct->is_int64) {
            ct->data = calloc(numel, sizeof(int64_t));
        } else {
            ct->data = calloc(numel, sizeof(float));
        }
        
        /* Special initialization for processed_lens = [0] */
        if (strcmp(name, "processed_lens") == 0 && ct->is_int64) {
            int64_t* p = (int64_t*)ct->data;
            p[0] = 0;
        }
        /* embed_states = zeros(1, 128, 3, 19) */
        if (strcmp(name, "embed_states") == 0) {
            /* already zeroed by calloc */
        }
        
        asr->num_caches++;
    }
}

static void free_caches(QuranAsr* asr) {
    for (int i = 0; i < asr->num_caches; i++) {
        free(asr->caches[i].data);
        asr->caches[i].data = NULL;
    }
    asr->num_caches = 0;
}

/* Create OrtValue from float data */
static OrtValue* create_ort_tensor_float(const int64_t* shape, int shape_len, const float* data, OrtMemoryInfo* mi, const OrtApi* api) {
    OrtValue* value;
    size_t num_elements = 1;
    for (int i = 0; i < shape_len; i++) {
        if (shape[i] < 0) {
            fprintf(stderr, "ERROR: create_ort_tensor_float: negative dimension %lld at index %d\n", (long long)shape[i], i);
            return NULL;
        }
        num_elements *= (size_t)shape[i];
    }
    OrtStatus* status = api->CreateTensorWithDataAsOrtValue(mi, (void*)data, num_elements * sizeof(float), shape, (size_t)shape_len, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value);
    if (status) {
        fprintf(stderr, "ERROR: CreateTensorWithDataAsOrtValue failed: %s\n", api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return NULL;
    }
    return value;
}

/* Create OrtValue from int64 data */
static OrtValue* create_ort_tensor_int64(const int64_t* shape, int shape_len, const int64_t* data, OrtMemoryInfo* mi, const OrtApi* api) {
    OrtValue* value;
    size_t num_elements = 1;
    for (int i = 0; i < shape_len; i++) {
        if (shape[i] < 0) {
            fprintf(stderr, "ERROR: create_ort_tensor_int64: negative dimension %lld at index %d\n", (long long)shape[i], i);
            return NULL;
        }
        num_elements *= (size_t)shape[i];
    }
    OrtStatus* status = api->CreateTensorWithDataAsOrtValue(mi, (void*)data, num_elements * sizeof(int64_t), shape, (size_t)shape_len, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &value);
    if (status) {
        fprintf(stderr, "ERROR: CreateTensorWithDataAsOrtValue failed: %s\n", api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return NULL;
    }
    return value;
}

static void destroy_ort_value(OrtValue* value, const OrtApi* api) {
    if (value) api->ReleaseValue(value);
}

/* Run a single inference step.
 * On success: *log_probs_len = number of frames in output, *vocab_size_out = model vocab. */
static bool run_inference(QuranAsr* asr, float* log_probs_out, int* log_probs_len, int* vocab_size_out) {
    const OrtApi* api = asr->api;
    
    /* Build input feed like Python reference: x + cache tensors in order */
    OrtValue* input_values[MAX_INPUT_TENSORS];
    const char* input_names[MAX_INPUT_TENSORS];
    int num_input_values = 0;
    
    /* x: [1, 61, 80] */
    int64_t x_shape[3] = {1, FBANK_CHUNK_FRAMES, FBANK_BINS};
    float* x_data = &asr->fbank_buffer[0][0];
    DBG("[DEBUG] Creating x tensor with shape [1, %d, %d]\n", FBANK_CHUNK_FRAMES, FBANK_BINS);
    input_values[num_input_values] = create_ort_tensor_float(x_shape, 3, x_data, asr->memory_info, api);
    if (!input_values[num_input_values]) {
        fprintf(stderr, "FATAL: Failed to create x tensor\n");
        return false;
    }
    input_names[num_input_values] = "x";
    num_input_values++;
    
    /* Cache tensors: add in same order as input_names */
    for (int i = 0; i < asr->num_inputs; i++) {
        const char* name = asr->input_names[i];
        if (strcmp(name, "x") == 0) continue;  /* "x" already added */
        
        /* Find the cache tensor with this name */
        bool found = false;
        for (int ci = 0; ci < asr->num_caches; ci++) {
            CacheTensor* ct = &asr->caches[ci];
            if (strcmp(ct->name, name) == 0) {
                if (ct->is_int64) {
                    DBG("[DEBUG] Creating cache tensor '%s' (int64) with shape_len=%d\n", name, ct->shape_len);
                    input_values[num_input_values] = create_ort_tensor_int64(ct->shape, ct->shape_len, (int64_t*)ct->data, asr->memory_info, api);
                } else {
                    DBG("[DEBUG] Creating cache tensor '%s' (float) with shape_len=%d\n", name, ct->shape_len);
                    input_values[num_input_values] = create_ort_tensor_float(ct->shape, ct->shape_len, (float*)ct->data, asr->memory_info, api);
                }
                if (!input_values[num_input_values]) {
                    fprintf(stderr, "FATAL: Failed to create cache tensor '%s'\n", name);
                    return false;
                }
                input_names[num_input_values] = name;
                num_input_values++;
                found = true;
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "Warning: cache tensor '%s' not found\n", name);
        }
    }
    
    char new_name[256];
    
    /* Map each cache tensor to its slot in the REQUESTED output array.
     *
     * ONNX Runtime fills output_values[i] from output_names[i], so the result
     * for new_<cache> lives at the slot we asked for -- not at the model's own
     * native output index. The two coincide today only because the model also
     * orders outputs as [log_probs, new_<inputs in order>]; keeping an explicit
     * slot map makes the copy-out correct regardless of that. */
    int cache_out_slot[MAX_CACHE_TENSORS];
    memset(cache_out_slot, -1, sizeof(cache_out_slot));
    
    /* Build output names list in same order as we pass input values */
    const char* output_names[MAX_OUTPUT_TENSORS];
    char* output_names_owned[MAX_OUTPUT_TENSORS];
    int num_output_names = 0;
    
    /* log_probs is always first output */
    output_names[num_output_names] = "log_probs";
    output_names_owned[num_output_names] = NULL;
    num_output_names++;
    
    for (int ci = 0; ci < asr->num_caches; ci++) {
        CacheTensor* ct = &asr->caches[ci];
        if (strcmp(ct->name, "x") == 0) continue;  /* No output for input "x" */
        
        snprintf(new_name, sizeof(new_name), "new_%s", ct->name);
        
        /* Verify the model actually exposes this output before requesting it. */
        bool exists = false;
        for (int j = 0; j < asr->num_outputs; j++) {
            if (strcmp(asr->output_names[j], new_name) == 0) { exists = true; break; }
        }
        if (!exists) {
            fprintf(stderr, "Warning: model has no output '%s'\n", new_name);
            continue;
        }
        
        char* owned = my_strdup(new_name);
        output_names[num_output_names] = owned;
        output_names_owned[num_output_names] = owned;
        cache_out_slot[ci] = num_output_names;
        num_output_names++;
    }
    
    /* Run inference */
    OrtValue* output_values[MAX_OUTPUT_TENSORS];
    
    /* Initialize output array to NULL - ORT will allocate OrtValue objects */
    for (int i = 0; i < MAX_OUTPUT_TENSORS; i++) {
        output_values[i] = NULL;
    }
    
    /* Debug: print input/output counts */
    DBG("[DEBUG] num_input_values=%d, num_output_names=%d\n", num_input_values, num_output_names);
    for (int i = 0; i < num_input_values; i++) {
        DBG("[DEBUG] Input[%d] = %s\n", i, input_names[i]);
    }
    for (int i = 0; i < num_output_names; i++) {
        DBG("[DEBUG] Output[%d] = %s\n", i, output_names[i]);
    }
    
    /* Debug: check all input tensor shapes from input info */
    for (int i = 0; i < asr->num_inputs; i++) {
        const char* type_str = asr->input_types[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? "float" : "int64";
        DBG("[DEBUG] Model input[%d] %s: type=%s, shape=[", i, asr->input_names[i], type_str);
        for (int d = 0; d < asr->input_shape_lens[i]; d++) {
            fprintf(stderr, "%s%lld", d>0?",":"", (long long)asr->input_shapes[i][d]);
        }
        fprintf(stderr, "]\n");
    }
    
    OrtStatus* status = api->Run(asr->session, asr->run_options,
                                  input_names, (const OrtValue* const*)input_values, (size_t)num_input_values,
                                  output_names, (size_t)num_output_names,
                                  output_values);
    
    /* Cleanup input OrtValues */
    for (int i = 0; i < num_input_values; i++) {
        destroy_ort_value(input_values[i], api);
    }
    
    if (status) {
        const char* msg = api->GetErrorMessage(status);
        fprintf(stderr, "Inference failed: %s\n", msg);
        api->ReleaseStatus(status);
        /* Cleanup output values */
        for (int i = 0; i < num_output_names; i++) {
            destroy_ort_value(output_values[i], api);
            free(output_names_owned[i]);
        }
        return false;
    }
    
    /* Extract log_probs (first output) */
    /* Debug: check output_values[0] is valid */
    if (output_values[0] == NULL) {
        fprintf(stderr, "[ERROR] output_values[0] is NULL!\n");
        return false;
    }
    
    OrtTensorTypeAndShapeInfo* out_info;
    api->GetTensorTypeAndShape(output_values[0], &out_info);
    
    int64_t out_shape[3];
    size_t out_dims;
    api->GetDimensionsCount(out_info, &out_dims);
    api->GetDimensions(out_info, out_shape, out_dims);
    api->ReleaseTensorTypeAndShapeInfo(out_info);
    
    /* out_shape = [N, T_out, vocab_size] */
    int N = (int)out_shape[0];
    int T_out = (int)out_shape[1];
    int vocab_size = (int)out_shape[2];
    
    DBG("[DEBUG] log_probs shape: [%d, %d, %d]\n", N, T_out, vocab_size);
    
    float* lp_data;
    api->GetTensorMutableData(output_values[0], (void**)&lp_data);
    
    /* Debug: print first few log_probs values */
    DBG("[DEBUG] First 10 log_probs values: ");
    for (int k = 0; k < 10 && k < N * T_out * vocab_size; k++) {
        fprintf(stderr, "%.4f ", lp_data[k]);
    }
    fprintf(stderr, "\n");
    
    /* Debug: print argmax for first few frames.
     * NOTE: the previous version also printed frame_lp[251], which is out of
     * bounds (vocab_size == 251 means valid indices are 0..250) and read into
     * the next frame's row. Only in-range indices are touched now. */
    DBG("[DEBUG] Argmax per frame (first 12 frames):\n");
    int dbg_frames = T_out < 12 ? T_out : 12;
    for (int t = 0; t < dbg_frames; t++) {
        float* frame_lp = &lp_data[t * vocab_size];
        
        int best_idx = 0;
        float best_val = frame_lp[0];
        for (int k = 1; k < vocab_size; k++) {
            float val = frame_lp[k];
            if (val > best_val) {
                best_val = val;
                best_idx = k;
            }
        }
        DBG("[DEBUG]   Frame %d: argmax=%d (%.4f) lp[blank=%d]=%.4f lp[0]=%.4f lp[1]=%.4f\n",
                t, best_idx, best_val, BLANK_ID, frame_lp[BLANK_ID], frame_lp[0], frame_lp[1]);
    }
    
    /* Optional per-step dump for cross-validation against decode_ref.py.
     * QASR_DUMP_LP=<path> appends one full T_out x vocab_size matrix per step,
     * preceded by a "STEP <n> T <T> V <V>" header, so a diff script can align
     * step-by-step and token-by-token. */
    const char* dump_path = getenv("QASR_DUMP_LP");
    if (dump_path && *dump_path) {
        FILE* df = fopen(dump_path, "a");
        if (df) {
            fprintf(df, "STEP %d T %d V %d\n", asr->inference_step, T_out, vocab_size);
            for (int t = 0; t < T_out; t++) {
                for (int v = 0; v < vocab_size; v++) {
                    fprintf(df, "%s%.9g", v ? " " : "", lp_data[t * vocab_size + v]);
                }
                fprintf(df, "\n");
            }
            fclose(df);
        } else {
            fprintf(stderr, "Warning: cannot open dump file %s\n", dump_path);
        }
    }
    
    /* Copy log_probs to output buffer with correct stride */
    size_t out_elements = (size_t)N * T_out * vocab_size;
    memcpy(log_probs_out, lp_data, out_elements * sizeof(float));
    *log_probs_len = T_out;
    *vocab_size_out = vocab_size;
    
    /* Update cache tensors from new_* outputs using the requested-slot map */
    for (int ci = 0; ci < asr->num_caches; ci++) {
        CacheTensor* ct = &asr->caches[ci];
        
        /* "x" input has no corresponding new_* output - skip */
        if (strcmp(ct->name, "x") == 0) continue;
        
        int new_idx = cache_out_slot[ci];
        if (new_idx < 0 || new_idx >= num_output_names || output_values[new_idx] == NULL) {
            fprintf(stderr, "Error: invalid output slot %d for cache '%s'\n", new_idx, ct->name);
            continue;
        }
        
        /* Get output tensor info */
        OrtTensorTypeAndShapeInfo* cache_out_info;
        api->GetTensorTypeAndShape(output_values[new_idx], &cache_out_info);
        
        int64_t cache_shape[5];
        size_t cache_dims;
        api->GetDimensionsCount(cache_out_info, &cache_dims);
        api->GetDimensions(cache_out_info, cache_shape, cache_dims);
        api->ReleaseTensorTypeAndShapeInfo(cache_out_info);
        
        /* Update cache shape if dynamic dims changed */
        size_t new_numel = 1;
        for (int d = 0; d < (int)cache_dims; d++) {
            int64_t dim = cache_shape[d];
            if (dim <= 0) dim = 1;
            if (d < 5) ct->shape[d] = dim;
            new_numel *= dim;
        }
        ct->num_elements = new_numel;
        ct->shape_len = (int)cache_dims;
        
        /* Allocate new buffer and copy data */
        void* new_data = malloc(new_numel * (ct->is_int64 ? sizeof(int64_t) : sizeof(float)));
        if (!new_data) {
            /* Memory allocation failed - continue with old data */
            continue;
        }
        
        if (ct->is_int64) {
            int64_t* src;
            api->GetTensorMutableData(output_values[new_idx], (void**)&src);
            memcpy(new_data, src, new_numel * sizeof(int64_t));
        } else {
            float* src;
            api->GetTensorMutableData(output_values[new_idx], (void**)&src);
            memcpy(new_data, src, new_numel * sizeof(float));
        }
        
        /* Free old buffer and update pointer */
        free(ct->data);
        ct->data = new_data;
    }
    
    /* Optional cache-state dump: lets an external replay diff the exact tensor
     * sizes and contents the engine carries between steps.
     * Format: "CSTEP <n> <name> <numeric) <numel> <shape> <sum> <sumsq>". */
    const char* cache_dump = getenv("QASR_DUMP_CACHE");
    if (cache_dump && *cache_dump) {
        FILE* cf = fopen(cache_dump, "a");
        if (cf) {
            for (int ci = 0; ci < asr->num_caches; ci++) {
                CacheTensor* ct = &asr->caches[ci];
                if (strcmp(ct->name, "x") == 0) continue;
                double sum = 0.0, sq = 0.0;
                size_t numel = ct->num_elements;
                if (ct->is_int64) {
                    int64_t* p = (int64_t*)ct->data;
                    for (size_t i = 0; i < numel; i++) { double v = (double)p[i]; sum += v; sq += v * v; }
                } else {
                    float* p = (float*)ct->data;
                    for (size_t i = 0; i < numel; i++) { double v = (double)p[i]; sum += v; sq += v * v; }
                }
                fprintf(cf, "CSTEP %d %s %s %zu [", asr->inference_step, ct->name,
                        ct->is_int64 ? "int64" : "float", numel);
                for (int d = 0; d < ct->shape_len; d++) {
                    fprintf(cf, "%s%lld", d ? "," : "", (long long)ct->shape[d]);
                }
                fprintf(cf, "] %.17g %.17g\n", sum, sq);
            }
            fclose(cf);
        }
    }
    
    /* Cleanup output OrtValues */
    for (int i = 0; i < num_output_names; i++) {
        destroy_ort_value(output_values[i], api);
        free(output_names_owned[i]);
    }
    
    return true;
}

/* Greedy CTC decode step */
static void greedy_decode_step(QuranAsr* asr, const float* log_probs, int T, int vocab_size) {
    for (int t = 0; t < T; t++) {
        const float* frame = log_probs + t * vocab_size;
        
        /* Argmax */
        float best_val = frame[0];
        int best_idx = 0;
        for (int i = 1; i < vocab_size; i++) {
            if (frame[i] > best_val) {
                best_val = frame[i];
                best_idx = i;
            }
        }
        
        /* CTC: skip blank and repeated tokens */
        if (best_idx == BLANK_ID) continue;
        if (best_idx == asr->last_token) continue;
        
        /* Emit token */
        const char* token_str = asr->vocab[best_idx] ? asr->vocab[best_idx] : "";
        int token_len = strlen(token_str);
        
        if (asr->transcript_len + token_len < (int)sizeof(asr->transcript) - 1) {
            strcpy(asr->transcript + asr->transcript_len, token_str);
            asr->transcript_len += token_len;
        }
        
        asr->last_token = best_idx;
    }
    
    /* Call partial callback if set */
    if (asr->partial_cb) {
        float confidence = 0.5f; /* Placeholder */
        asr->partial_cb(asr->transcript, confidence, asr->user_data);
    }
}

/* Append audio samples to the internal buffer */
static bool quran_asr_append_audio(QuranAsr* asr, const float* samples, int count) {
    if (asr->all_audio_len + count > asr->all_audio_cap) {
        int new_cap = (asr->all_audio_cap == 0) ? 65536 : asr->all_audio_cap * 2;
        while (asr->all_audio_len + count > new_cap) new_cap *= 2;
        float* new_buf = (float*)realloc(asr->all_audio, new_cap * sizeof(float));
        if (!new_buf) return false;
        asr->all_audio = new_buf;
        asr->all_audio_cap = new_cap;
    }
    memcpy(asr->all_audio + asr->all_audio_len, samples, count * sizeof(float));
    asr->all_audio_len += count;
    return true;
}

/* Process streaming audio - appends samples and runs inference when a full step is ready.
 * Returns true if an inference step was completed.
 * Each step consumes 10000 samples (61 fbank frames with overlap), advances by 7680 samples. */
bool quran_asr_process(QuranAsr* asr, const float* samples, int count) {
    if (!asr || !samples || count <= 0) return false;
    
    /* Append new samples to the audio history */
    if (!quran_asr_append_audio(asr, samples, count)) {
        snprintf(asr->last_error, sizeof(asr->last_error), "audio buffer realloc failed");
        return false;
    }
    
    /* Each inference step needs 10000 samples starting from step*7680
     * We need at least step*7680 + 10000 samples available */
    int needed_samples = asr->inference_step * T_ADVANCE * FBANK_FRAME_SHIFT + FBANK_CHUNK_SAMPLES;
    
    if (asr->all_audio_len < needed_samples) {
        return false;  /* Not enough audio yet */
    }
    
    /* Extract frames for this step from the FULL audio history.
     *
     * decode_ref.py computes fbank over the whole file once (reflection padding
     * only at the true file boundaries) and then slides a 61-frame window by
     * 48 frames. Slicing the whole-file fbank at [step*48, step*48+61) is
     * exactly what fbank_compute_frames() reproduces, so the features fed to
     * the model are identical between the C engine and the Python reference.
     *
     * (The previous code called fbank_compute() on the isolated 10000-sample
     * window, which injected reflected samples at every window start and made
     * step>=1 diverge from the reference.) */
    fbank_compute_frames(&asr->fbank, asr->all_audio, asr->all_audio_len,
                         asr->inference_step * T_ADVANCE, FBANK_CHUNK_FRAMES,
                         &asr->fbank_buffer[0][0]);
    
    /* Optional fbank dump, same layout as the reference dump: 61 rows x 80. */
    const char* fb_dump = getenv("QASR_DUMP_FBANK");
    if (fb_dump && *fb_dump) {
        FILE* ff = fopen(fb_dump, "a");
        if (ff) {
            fprintf(ff, "STEP %d\n", asr->inference_step);
            for (int t = 0; t < FBANK_CHUNK_FRAMES; t++) {
                for (int b = 0; b < FBANK_BINS; b++) {
                    fprintf(ff, "%s%.9g", b ? " " : "", asr->fbank_buffer[t][b]);
                }
                fprintf(ff, "\n");
            }
            fclose(ff);
        }
    }
    
    /* Run inference */
    float log_probs[FBANK_CHUNK_FRAMES * 256];
    int log_probs_len, vocab_size;
    
    if (!run_inference(asr, log_probs, &log_probs_len, &vocab_size)) {
        if (!asr->last_error[0])
            snprintf(asr->last_error, sizeof(asr->last_error), "inference step %d failed", asr->inference_step);
        return false;
    }
    
    /* Greedy decode - use actual vocab_size from model output */
    greedy_decode_step(asr, log_probs, log_probs_len, vocab_size);
    
    asr->inference_step++;
    return true;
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

void quran_asr_reset(QuranAsr* asr) {
    if (!asr) return;
    
    asr->transcript_len = 0;
    asr->transcript[0] = '\0';
    asr->last_token = -1;
    asr->all_audio_len = 0;
    asr->inference_step = 0;
    
    /* Reset caches to initial state */
    free_caches(asr);
    init_caches(asr);
}

const char* quran_asr_get_transcript(QuranAsr* asr) {
    return asr ? asr->transcript : "";
}

int quran_asr_get_step_count(QuranAsr* asr) {
    return asr ? asr->inference_step : 0;
}

int quran_asr_get_audio_len(QuranAsr* asr) {
    return asr ? asr->all_audio_len : 0;
}

/* Load tokens from file */
static bool load_tokens(QuranAsr* asr) {
    FILE* f = fopen(asr->tokens_path, "r");
    if (!f) {
        fprintf(stderr, "Failed to open tokens file: %s\n", asr->tokens_path);
        return false;
    }
    
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        /* Trim */
        char* end = line + strlen(line) - 1;
        while (end >= line && (*end == '\n' || *end == '\r' || *end == ' ')) *end-- = '\0';
        
        if (!*line) continue;
        
        /* Parse: token id */
        char* space = strrchr(line, ' ');
        if (!space) continue;
        *space = '\0';
        char* token = line;
        int id = atoi(space + 1);
        
        if (id >= 0 && id < MAX_TOKENS) {
            asr->vocab[id] = my_strdup(token);
        }
    }
    
    fclose(f);
    
    /* Verify blank token */
    if (!asr->vocab[BLANK_ID]) {
        asr->vocab[BLANK_ID] = my_strdup("");
    }
    
    return true;
}

const char* quran_asr_last_error(QuranAsr* asr) {
    return (asr && asr->last_error[0]) ? asr->last_error : "";
}

const char* quran_asr_version(void) {
    return QURAN_ASR_VERSION;
}
