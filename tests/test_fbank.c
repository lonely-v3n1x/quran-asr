#include "fbank.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// Write fbank output to a file for comparison
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_fbank <raw_f32_file>\n"); return 1; }
    
    Fbank fb;
    fbank_init(&fb);
    
    // Read raw float32 audio
    FILE* f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n_samples = size / sizeof(float);
    float* audio = malloc(n_samples * sizeof(float));
    fread(audio, sizeof(float), n_samples, f);
    fclose(f);
    
    // Need at least one chunk's worth of samples (10000 = 61 frames).
    if (n_samples < FBANK_CHUNK_SAMPLES) {
        fprintf(stderr, "need at least %d samples, got %d\n", FBANK_CHUNK_SAMPLES, n_samples);
        return 1;
    }
    
    // Compute the first chunk using the validated frame-addressable path.
    // fbank_compute() is the legacy per-window variant that reflects at every
    // window edge and diverges from torchaudio from step 1 onward; the engine
    // itself uses fbank_compute_frames() (see VALIDATION.md 2.2). Timing and
    // comparison here must exercise the function that actually ships.
    float output[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS];
    fbank_compute_frames(&fb, audio, n_samples, 0, FBANK_CHUNK_FRAMES, &output[0][0]);
    
    // Write to text for comparison
    FILE* out = fopen("fbank_c.txt", "w");
    for (int t = 0; t < FBANK_CHUNK_FRAMES; t++) {
        for (int m = 0; m < FBANK_NUM_BINS; m++) {
            fprintf(out, "%.6f ", output[t][m]);
        }
        fprintf(out, "\n");
    }
    fclose(out);
    
    printf("Wrote fbank_c.txt: %d frames x %d bins\n", FBANK_CHUNK_FRAMES, FBANK_NUM_BINS);
    
    // Time the computation on the same frame-addressable path that ships.
    clock_t start = clock();
    const int N = 20;
    for (int i = 0; i < N; i++) {
        fbank_compute_frames(&fb, audio, n_samples, 0, FBANK_CHUNK_FRAMES, &output[0][0]);
    }
    clock_t end = clock();
    double ms_per_chunk = (end - start) * 1000.0 / CLOCKS_PER_SEC / (double)N;
    printf("fbank compute: %.2f ms per chunk (%.2f ms per frame)\n",
           ms_per_chunk, ms_per_chunk / FBANK_CHUNK_FRAMES);
    
    free(audio);
    return 0;
}
