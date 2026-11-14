/*
 * Direct ONNX test: run inference and dump log_probs for comparison with Python
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include <onnxruntime_c_api.h>

#define ORT_API_VERSION 22

static const OrtApi* api = NULL;

/* Constants from quran_asr.h */
#define FBANK_CHUNK_FRAMES 61
#define FBANK_BINS 80
#define T_ADVANCE 48
#define BLANK_ID 250

/* Fbank computation state */
typedef struct {
    float window[400];              /* povey window */
    float mel_filters[80][257];     /* mel filterbank */
    float fft_weights_re[257][512];
    float fft_weights_im[257][512];
    int initialized;
} Fbank;

/* Simple FFT (DFT for power-of-2 sizes) */
static void fft_real(float* xr, float* xi, int n) {
    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 0; i < n - 1; i++) {
        if (i < j) {
            float tr = xr[i], ti = xi[i];
            xr[i] = xr[j]; xi[i] = xi[j];
            xr[j] = tr; xi[j] = ti;
        }
        int m = n >> 1;
        while (j & m) {
            j ^= m;
            m >>= 1;
        }
        j ^= m;
    }
    
    /* Cooley-Tukey FFT */
    for (int len = 2; len <= n; len <<= 1) {
        float wtr = cosf(-2 * M_PI / len);
        float wti = sinf(-2 * M_PI / len);
        for (int i = 0; i < n; i += len) {
            float wr = 1, wi = 0;
            for (int k = 0; k < len/2; k++) {
                float tr = wr * xr[i + k + len/2] - wi * xi[i + k + len/2];
                float ti = wr * xi[i + k + len/2] + wi * xr[i + k + len/2];
                xr[i + k + len/2] -= tr;
                xi[i + k + len/2] -= ti;
                xr[i + k] += tr;
                xi[i + k] += ti;
                float nwr = wr * wtr - wi * wti;
                float nwi = wr * wti + wi * wtr;
                wr = nwr; wi = nwi;
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_logprobs <model.onnx> <audio.raw>\n");
        return 1;
    }
    
    const char* model_path = argv[1];
    const char* audio_path = argv[2];
    
    /* Load ONNX model */
    OrtEnv* env = NULL;
    OrtSession* session = NULL;
    OrtSessionOptions* opts = NULL;
    OrtMemoryInfo* mem_info = NULL;
    
    api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) {
        fprintf(stderr, "Failed to get ONNX Runtime API\n");
        return 1;
    }
    
    api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "test", &env);
    api->CreateSessionOptions(&opts);
    api->CreateMemoryInfoForHost(&mem_info);
    api->SessionCreate(model_path, opts, &session);
    
    /* Get input info */
    size_t num_inputs = 0;
    api->SessionGetInputCount(session, &num_inputs);
    
    char** input_names = malloc(num_inputs * sizeof(char*));
    char** output_names = malloc(num_inputs * sizeof(char*));
    
    OrtTensorTypeAndShapeInfo** input_infos = calloc(num_inputs, sizeof(OrtTensorTypeAndShapeInfo*));
    OrtTensorTypeAndShapeInfo** output_infos = calloc(num_inputs, sizeof(OrtTensorTypeAndShapeInfo*));
    
    for (size_t i = 0; i < num_inputs; i++) {
        api->SessionGetInputName(session, i, mem_info, &input_names[i]);
        OrtTypeInfo* type_info;
        api->SessionGetInputTypeInfo(session, i, &type_info);
        api->CastTypeInfoToTensorInfo(type_info, &input_infos[i]);
        api->ReleaseTypeInfo(type_info);
    }
    
    size_t num_outputs = 0;
    api->SessionGetOutputCount(session, &num_outputs);
    for (size_t i = 0; i < num_outputs; i++) {
        api->SessionGetOutputName(session, i, mem_info, &output_names[i]);
        OrtTypeInfo* type_info;
        api->SessionGetOutputTypeInfo(session, i, &type_info);
        api->CastTypeInfoToTensorInfo(type_info, &output_infos[i]);
        api->ReleaseTypeInfo(type_info);
    }
    
    /* Print input/output summary */
    printf("=== Model I/O ===\n");
    printf("Inputs: %zu\n", num_inputs);
    for (size_t i = 0; i < num_inputs; i++) {
        size_t dims;
        api->GetDimensionsCount(input_infos[i], &dims);
        int64_t shape[5];
        api->GetDimensions(input_infos[i], shape, dims);
        printf("  [%zu] %s: shape=[", i, input_names[i]);
        for (size_t d = 0; d < dims; d++) {
            printf("%s%lld", d > 0 ? "," : "", (long long)shape[d]);
        }
        printf("]\n");
    }
    
    printf("Outputs: %zu\n", num_outputs);
    for (size_t i = 0; i < num_outputs; i++) {
        size_t dims;
        api->GetDimensionsCount(output_infos[i], &dims);
        int64_t shape[5];
        api->GetDimensions(output_infos[i], shape, dims);
        printf("  [%zu] %s: shape=[", i, output_names[i]);
        for (size_t d = 0; d < dims; d++) {
            printf("%s%lld", d > 0 ? "," : "", (long long)shape[d]);
        }
        printf("]\n");
    }
    
    /* Read audio */
    FILE* f = fopen(audio_path, "rb");
    if (!f) {
        perror("audio file");
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long audio_bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n_samples = audio_bytes / sizeof(float);
    float* audio = malloc(n_samples * sizeof(float));
    fread(audio, sizeof(float), n_samples, f);
    fclose(f);
    printf("Audio: %d samples (%.2f sec @ 16kHz)\n", n_samples, n_samples / 16000.0);
    
    /* Compute fbank manually (simplified) */
    printf("Computing fbank...\n");
    
    /* For now, let's just use zeros and see if inference runs */
    
    /* Initialize cache tensors */
    int num_caches = 0;
    int cache_shapes[100][5];
    int cache_shape_lens[100];
    int cache_is_int64[100];
    void* cache_data[100];
    int cache_num_elements[100];
    char* cache_names[100];
    
    for (size_t i = 0; i < num_inputs; i++) {
        size_t dims = 0;
        api->GetDimensionsCount(input_infos[i], &dims);
        int64_t shape[5];
        api->GetDimensions(input_infos[i], shape, dims);
        
        cache_names[num_caches] = input_names[i];
        cache_shape_lens[num_caches] = dims;
        for (size_t d = 0; d < dims; d++) {
            cache_shapes[num_caches][d] = shape[d] > 0 ? shape[d] : 1;
        }
        
        ONNXTensorElementDataType type;
        api->GetTensorElementType(input_infos[i], &type);
        cache_is_int64[num_caches] = (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        
        size_t numel = 1;
        for (size_t d = 0; d < dims; d++) {
            numel *= cache_shapes[num_caches][d];
        }
        cache_num_elements[num_caches] = numel;
        
        /* Initialize */
        if (cache_is_int64[num_caches]) {
            cache_data[num_caches] = calloc(numel, sizeof(int64_t));
            if (strcmp(input_names[i], "processed_lens") == 0) {
                ((int64_t*)cache_data[num_caches])[0] = 0;
            }
        } else {
            cache_data[num_caches] = calloc(numel, sizeof(float));
        }
        
        num_caches++;
    }
    
    printf("Created %d cache tensors\n", num_caches);
    
    /* Build input feeds */
    OrtValue* input_values[100] = {0};
    const char* feed_names[100];
    int n_inputs = 0;
    
    /* x input: [1, 61, 80] - zeros for now */
    float x_data[1*61*80];
    memset(x_data, 0, sizeof(x_data));
    int64_t x_shape[3] = {1, 61, 80};
    api->CreateTensorWithDataAsOrtValue(mem_info, x_data, sizeof(x_data), x_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_values[n_inputs]);
    feed_names[n_inputs] = "x";
    n_inputs++;
    
    /* Cache tensors */
    for (int ci = 0; ci < num_caches; ci++) {
        if (strcmp(cache_names[ci], "x") == 0) continue;
        
        OrtValue* val = NULL;
        if (cache_is_int64[ci]) {
            api->CreateTensorWithDataAsOrtValue(mem_info, cache_data[ci], cache_num_elements[ci] * sizeof(int64_t), 
                                                 (int64_t*)cache_shapes[ci], cache_shape_lens[ci],
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &val);
        } else {
            api->CreateTensorWithDataAsOrtValue(mem_info, cache_data[ci], cache_num_elements[ci] * sizeof(float),
                                                 cache_shapes[ci], cache_shape_lens[ci],
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &val);
        }
        input_values[n_inputs] = val;
        feed_names[n_inputs] = cache_names[ci];
        n_inputs++;
    }
    
    printf("Feeding %d inputs to ONNX\n", n_inputs);
    
    /* Build output names */
    char* out_names[100] = {0};
    out_names[0] = "log_probs";
    int n_outputs = 1;
    
    int cache_out_index[100];
    memset(cache_out_index, -1, sizeof(cache_out_index));
    
    for (int ci = 0; ci < num_caches; ci++) {
        if (strcmp(cache_names[ci], "x") == 0) continue;
        
        char new_name[256];
        snprintf(new_name, sizeof(new_name), "new_%s", cache_names[ci]);
        out_names[n_outputs] = strdup(new_name);
        
        /* Find in model outputs */
        for (size_t j = 0; j < num_outputs; j++) {
            if (strcmp(output_names[j], new_name) == 0) {
                cache_out_index[ci] = n_outputs;
                break;
            }
        }
        n_outputs++;
    }
    
    printf("Requesting %d outputs: %s", n_outputs, out_names[0]);
    for (int i = 1; i < n_outputs && i < 10; i++) {
        printf(", %s", out_names[i]);
    }
    if (n_outputs > 10) printf(" ...\n");
    else printf("\n");
    
    /* Run */
    OrtValue* output_values[100] = {0};
    for (int i = 0; i < 100; i++) output_values[i] = NULL;
    
    OrtStatus* status = api->Run(session, NULL,
                                  (const OrtValue* const*)input_values, feed_names, n_inputs,
                                  out_names, n_outputs, output_values);
    
    if (status) {
        fprintf(stderr, "Run failed: %s\n", api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return 1;
    }
    
    printf("Inference succeeded!\n");
    
    /* Get log_probs */
    OrtTensorTypeAndShapeInfo* out_info;
    api->GetTensorTypeAndShape(output_values[0], &out_info);
    
    size_t out_dims;
    api->GetDimensionsCount(out_info, &out_dims);
    int64_t out_shape[3];
    api->GetDimensions(out_info, out_shape, out_dims);
    api->ReleaseTensorTypeAndShapeInfo(out_info);
    
    printf("log_probs shape: [%lld, %lld, %lld]\n", (long long)out_shape[0], (long long)out_shape[1], (long long)out_shape[2]);
    
    float* lp_data;
    api->GetTensorMutableData(output_values[0], (void**)&lp_data);
    
    /* Save log_probs */
    FILE* out_f = fopen("phase1/log_probs_c.txt", "w");
    for (int64_t t = 0; t < out_shape[1]; t++) {
        for (int64_t v = 0; v < out_shape[2]; v++) {
            fprintf(out_f, "%.10f ", lp_data[t * out_shape[2] + v]);
        }
        fprintf(out_f, "\n");
    }
    fclose(out_f);
    printf("Saved log_probs to phase1/log_probs_c.txt\n");
    
    /* Cleanup */
    for (int i = 0; i < n_inputs; i++) {
        if (input_values[i]) api->ReleaseValue(input_values[i]);
    }
    for (int i = 0; i < n_outputs; i++) {
        if (out_names[i]) free(out_names[i]);
    }
    for (size_t i = 0; i < num_inputs; i++) {
        api->ReleaseAllocator(input_infos[i]);
    }
    for (size_t i = 0; i < num_outputs; i++) {
        api->ReleaseAllocator(output_infos[i]);
    }
    for (int ci = 0; ci < num_caches; ci++) {
        free(cache_data[ci]);
    }
    free(input_names);
    free(output_names);
    free(input_infos);
    free(output_infos);
    free(cache_names);
    
    api->ReleaseValue(output_values[0]);
    api->ReleaseSessionOptions(opts);
    api->ReleaseEnv(env);
    
    printf("Done.\n");
    return 0;
}