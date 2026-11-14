#include <stdio.h>
#include <stdlib.h>
#include "onnxruntime/core/session/onnxruntime_c_api.h"

#define ORT_API_VERSION 22

int main() {
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    
    OrtEnv* env;
    api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "test", &env);
    
    OrtSessionOptions* opts;
    api->CreateSessionOptions(&opts);
    
    OrtSession* sess;
    OrtStatus* status = api->CreateSession(env, "/home/ysre/Downloads/zipformer_p_arabic_v3.1.int8.onnx", opts, &sess);
    if (status) {
        printf("CreateSession failed: %s\n", api->GetErrorMessage(status));
        api->ReleaseStatus(status);
        return 1;
    }
    
    size_t num_inputs;
    api->SessionGetInputCount(sess, &num_inputs);
    
    printf("Num inputs: %zu\n", num_inputs);
    
    for (size_t i = 0; i < num_inputs && i < 100; i++) {
        OrtTypeInfo* type_info;
        api->SessionGetInputTypeInfo(sess, i, &type_info);
        
        const OrtTensorTypeAndShapeInfo* shape_info;
        api->CastTypeInfoToTensorInfo(type_info, &shape_info);
        
        size_t num_dims;
        api->GetDimensionsCount(shape_info, &num_dims);
        
        int64_t dims[10];
        api->GetDimensions(shape_info, dims, num_dims);
        
        ONNXTensorElementDataType input_type;
        api->GetTensorElementType(shape_info, &input_type);
        
        printf("[%zu] Input: type=%d, num_dims=%zu, dims=[", i, input_type, num_dims);
        for (size_t d = 0; d < num_dims; d++) {
            printf("%s%lld", d > 0 ? "," : "", (long long)dims[d]);
        }
        printf("]\n");
        
        api->ReleaseTypeInfo(type_info);
    }
    
    api->ReleaseSession(sess);
    api->ReleaseSessionOptions(opts);
    api->ReleaseEnv(env);
    
    return 0;
}
