#define _POSIX_C_SOURCE 200809L

#include "fbank.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_fbank <raw_f32_file>\n");
        return 1;
    }

    FILE* f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size <= 0) {
        fclose(f);
        fprintf(stderr, "empty or unreadable file: %s\n", argv[1]);
        return 1;
    }
    int n_samples = (int)(size / (long)sizeof(float));
    float* audio = (float*)malloc((size_t)n_samples * sizeof(float));
    if (!audio) {
        fclose(f);
        return 1;
    }
    size_t got = fread(audio, sizeof(float), (size_t)n_samples, f);
    fclose(f);
    if ((int)got != n_samples) {
        free(audio);
        fprintf(stderr, "short read\n");
        return 1;
    }

    if (n_samples < FBANK_CHUNK_SAMPLES) {
        free(audio);
        fprintf(stderr, "need at least %d samples, got %d\n", FBANK_CHUNK_SAMPLES, n_samples);
        return 1;
    }

    Fbank fb_simd, fb_c99;
    fbank_init_ex(&fb_simd, true);
    fbank_init_ex(&fb_c99, false);

    float out_simd[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS];
    float out_c99[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS];

    fbank_compute_frames(&fb_simd, audio, n_samples, 0, FBANK_CHUNK_FRAMES, &out_simd[0][0]);
    fbank_compute_frames(&fb_c99, audio, n_samples, 0, FBANK_CHUNK_FRAMES, &out_c99[0][0]);

    double max_diff = 0.0;
    for (int t = 0; t < FBANK_CHUNK_FRAMES; t++) {
        for (int m = 0; m < FBANK_NUM_BINS; m++) {
            double d = fabs((double)out_simd[t][m] - (double)out_c99[t][m]);
            if (d > max_diff) max_diff = d;
        }
    }
    printf("SIMD(%s) vs C99 max|diff| = %.3e\n",
           fb_simd.use_avx2 ? "AVX2+FMA" : "fallback", max_diff);
    if (max_diff > 1e-6) {
        fprintf(stderr, "FAIL: SIMD vs C99 divergence %.3e > 1e-6\n", max_diff);
        free(audio);
        return 1;
    }

    FILE* out = fopen("fbank_c.txt", "w");
    if (!out) {
        free(audio);
        return 1;
    }
    for (int t = 0; t < FBANK_CHUNK_FRAMES; t++) {
        for (int m = 0; m < FBANK_NUM_BINS; m++) {
            fprintf(out, "%.6f ", out_simd[t][m]);
        }
        fprintf(out, "\n");
    }
    fclose(out);
    printf("Wrote fbank_c.txt: %d frames x %d bins\n", FBANK_CHUNK_FRAMES, FBANK_NUM_BINS);

    const int N = 200;
    double t0 = monotonic_ms();
    for (int i = 0; i < N; i++) {
        fbank_compute_frames(&fb_c99, audio, n_samples, 0, FBANK_CHUNK_FRAMES, &out_c99[0][0]);
    }
    double c99_ms = (monotonic_ms() - t0) / (double)N;

    t0 = monotonic_ms();
    for (int i = 0; i < N; i++) {
        fbank_compute_frames(&fb_simd, audio, n_samples, 0, FBANK_CHUNK_FRAMES, &out_simd[0][0]);
    }
    double simd_ms = (monotonic_ms() - t0) / (double)N;

    printf("fbank C99 : %.3f ms/chunk (%.2f us/frame)\n",
           c99_ms, c99_ms * 1000.0 / FBANK_CHUNK_FRAMES);
    printf("fbank SIMD: %.3f ms/chunk (%.2f us/frame)  [%.2fx vs C99]\n",
           simd_ms, simd_ms * 1000.0 / FBANK_CHUNK_FRAMES,
           simd_ms > 0.0 ? c99_ms / simd_ms : 0.0);

    free(audio);
    return 0;
}
