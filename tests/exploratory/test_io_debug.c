/*
 * Debug test to verify input/output ordering and tensor mapping
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "quran_asr.h"
#include "fbank.h"

/* ONNX Runtime includes */
#include <onnxruntime_c_api.h>

#define ORT_API_VERSION 22
static const OrtApi* ort_api = NULL;

/* Global for debugging */
static void dump_tensors(QuranAsr* asr) {
    printf("\n=== Cache Tensors ===\n");
    for (int i = 0; i < asr->num_caches; i++) {
        CacheTensor* ct = &asr->caches[i];
        printf("[%d] %s: shape_len=%d numel=%zu is_int64=%d\n", 
               i, ct->name, ct->shape_len, ct->num_elements, ct->is_int64);
    }
    
    printf("\n=== Model Inputs (from ONNX) ===\n");
    for (int i = 0; i < asr->num_inputs; i++) {
        printf("[%d] %s\n", i, asr->input_names[i]);
    }
    
    printf("\n=== Model Outputs (from ONNX) ===\n");
    for (int i = 0; i < asr->num_outputs; i++) {
        printf("[%d] %s\n", i, asr->output_names[i]);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_io_debug <model.onnx> <tokens.txt>\n");
        return 1;
    }
    
    const char* model_path = argv[1];
    const char* tokens_path = argv[2];
    
    printf("Initializing ASR engine...\n");
    QuranAsr* asr = quran_asr_init(model_path, tokens_path);
    if (!asr) {
        fprintf(stderr, "FAILED to initialize ASR engine\n");
        return 1;
    }
    
    dump_tensors(asr);
    
    quran_asr_free(asr);
    printf("\nDone.\n");
    return 0;
}