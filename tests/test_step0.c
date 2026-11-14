/*
 * Minimal single-step harness: feed a known-good 61x80 fbank chunk with
 * zero-initialised caches and dump log_probs, so the C model invocation can be
 * compared against onnxruntime-python on identical input.
 *
 * usage: test_step0 <model.onnx> <chunk.bin> <out.txt>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <onnxruntime_c_api.h>

#define ORT_API_VERSION 22
#define T_INPUT 61
#define BINS 80

static const OrtApi* api = NULL;

static OrtValue* mkf(const int64_t* shape, int n, void* data, OrtMemoryInfo* mi) {
    size_t numel = 1;
    for (int i = 0; i < n; i++) numel *= (size_t)shape[i];
    OrtValue* v = NULL;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        mi, data, numel * sizeof(float), shape, (size_t)n,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v);
    if (st) { fprintf(stderr, "mkf: %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); return NULL; }
    return v;
}

static OrtValue* mki(const int64_t* shape, int n, void* data, OrtMemoryInfo* mi) {
    size_t numel = 1;
    for (int i = 0; i < n; i++) numel *= (size_t)shape[i];
    OrtValue* v = NULL;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        mi, data, numel * sizeof(int64_t), shape, (size_t)n,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &v);
    if (st) { fprintf(stderr, "mki: %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); return NULL; }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: test_step0 <model> <chunk.bin> <out.txt>\n"); return 1; }

    api = OrtGetApiBase()->GetApi(ORT_API_VERSION);

    /* x */
    float* x = malloc(T_INPUT * BINS * sizeof(float));
    FILE* cf = fopen(argv[2], "rb");
    if (!cf) { perror("chunk"); return 1; }
    if (fread(x, sizeof(float), T_INPUT * BINS, cf) != (size_t)(T_INPUT * BINS)) {
        fprintf(stderr, "short chunk read\n"); return 1;
    }
    fclose(cf);

    OrtEnv* env = NULL; OrtSession* sess = NULL;
    OrtSessionOptions* opts = NULL; OrtMemoryInfo* mi = NULL; OrtAllocator* allocator = NULL;
    api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "step0", &env);
    api->CreateSessionOptions(&opts);
    api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi); api->GetAllocatorWithDefaultOptions(&allocator);
    OrtStatus* st = api->CreateSession(env, argv[1], opts, &sess);
    if (st) { fprintf(stderr, "session: %s\n", api->GetErrorMessage(st)); return 1; }

    size_t nin = 0, nout = 0;
    api->SessionGetInputCount(sess, &nin);
    api->SessionGetOutputCount(sess, &nout);

    const char** in_names = calloc(nin, sizeof(char*));
    OrtValue** in_vals = calloc(nin, sizeof(OrtValue*));
    void** in_blocks = calloc(nin, sizeof(void*));

    for (size_t i = 0; i < nin; i++) {
        char* nm = NULL;
        api->SessionGetInputName(sess, i, allocator, &nm);
        in_names[i] = nm;

        OrtTypeInfo* ti = NULL;
        api->SessionGetInputTypeInfo(sess, i, &ti);
        const OrtTensorTypeAndShapeInfo* tsi = NULL;
        api->CastTypeInfoToTensorInfo(ti, &tsi);

        size_t nd = 0;
        api->GetDimensionsCount(tsi, &nd);
        int64_t shape[8];
        api->GetDimensions(tsi, shape, nd);

        ONNXTensorElementDataType et;
        api->GetTensorElementType(tsi, &et);

        size_t numel = 1;
        for (size_t d = 0; d < nd; d++) {
            if (shape[d] <= 0) shape[d] = 1;   /* dynamic dim -> 1, same as python */
            numel *= (size_t)shape[d];
        }

        if (strcmp(nm, "x") == 0) {
            in_vals[i] = mkf(shape, (int)nd, x, mi);
        } else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            int64_t* buf = calloc(numel, sizeof(int64_t));  /* processed_lens = [0] */
            in_blocks[i] = buf;
            in_vals[i] = mki(shape, (int)nd, buf, mi);
        } else {
            float* buf = calloc(numel, sizeof(float));      /* zeros */
            in_blocks[i] = buf;
            in_vals[i] = mkf(shape, (int)nd, buf, mi);
        }
        if (!in_vals[i]) { fprintf(stderr, "input %s failed\n", nm); return 1; }
        api->ReleaseTypeInfo(ti);
    }

    /* request only log_probs */
    const char* out_names[1] = {"log_probs"};
    OrtValue* outs[1] = {NULL};
    st = api->Run(sess, NULL, in_names, (const OrtValue* const*)in_vals, nin,
                  out_names, 1, outs);
    if (st) { fprintf(stderr, "run: %s\n", api->GetErrorMessage(st)); return 1; }

    OrtTensorTypeAndShapeInfo* info = NULL;
    api->GetTensorTypeAndShape(outs[0], &info);
    int64_t shp[3]; size_t nd = 0;
    api->GetDimensionsCount(info, &nd);
    api->GetDimensions(info, shp, nd);
    api->ReleaseTensorTypeAndShapeInfo(info);
    printf("log_probs shape [%lld,%lld,%lld]\n", (long long)shp[0], (long long)shp[1], (long long)shp[2]);

    float* lp = NULL;
    api->GetTensorMutableData(outs[0], (void**)&lp);
    FILE* of = fopen(argv[3], "w");
    for (int64_t t = 0; t < shp[1]; t++) {
        for (int64_t v = 0; v < shp[2]; v++) {
            fprintf(of, "%s%.9g", v ? " " : "", lp[t * shp[2] + v]);
        }
        fprintf(of, "\n");
    }
    fclose(of);
    printf("wrote %s\n", argv[3]);
    return 0;
}
