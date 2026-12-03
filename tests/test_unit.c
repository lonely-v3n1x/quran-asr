/*
 * Standalone C unit tests for filterbank, AVX2 kernels, and CTC decoding.
 * Requires no ONNX Runtime shared library and no .onnx model.
 */

#include "fbank.h"
#include "quran_asr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

static void test_argmax_equivalence(void) {
    const int lengths[] = {1, 2, 7, 8, 9, 15, 16, 17, 250, 251, 256, 513};
    const int n_lengths = (int)(sizeof(lengths) / sizeof(lengths[0]));

    float buf[600];
    for (int li = 0; li < n_lengths; li++) {
        int n = lengths[li];

        /* 1. Pseudo-random negative log-probs */
        for (int i = 0; i < n; i++) {
            buf[i] = -0.1f * (float)((i * 37 + 13) % 97) - 0.001f * (float)i;
        }
        int s = qasr_argmax_f32(buf, n, false);
        int v = qasr_argmax_f32(buf, n, true);
        CHECK(s == v, "argmax mismatch on pseudo-random array");

        /* 2. Tie-breaking: first index must win */
        for (int i = 0; i < n; i++) buf[i] = -5.0f;
        if (n >= 3) {
            buf[1] = -1.25f;
            buf[n - 1] = -1.25f;
            if (n > 9) buf[9] = -1.25f;
            CHECK(qasr_argmax_f32(buf, n, false) == 1, "scalar argmax tie failed");
            CHECK(qasr_argmax_f32(buf, n, true) == 1, "AVX2 argmax tie failed");
        }

        /* 3. Extreme negative values */
        for (int i = 0; i < n; i++) buf[i] = -INFINITY;
        buf[n - 1] = -1e30f;
        CHECK(qasr_argmax_f32(buf, n, false) == n - 1, "scalar -inf argmax failed");
        CHECK(qasr_argmax_f32(buf, n, true) == n - 1, "AVX2 -inf argmax failed");
    }
    printf("PASS: argmax_equivalence (%d lengths x 3 patterns)\n", n_lengths);
}

static void test_ctc_blank_reset_and_collapse(void) {
    char* vocab[256];
    memset(vocab, 0, sizeof(vocab));
    vocab[0] = "A";
    vocab[1] = "B";
    vocab[250] = "";

    /* Test 1: [A, A, BLANK, A] -> "AA" */
    float lp1[4 * 251];
    for (int i = 0; i < 4 * 251; i++) lp1[i] = -10.0f;
    lp1[0 * 251 + 0] = -0.1f;   /* A */
    lp1[1 * 251 + 0] = -0.1f;   /* A (collapsed) */
    lp1[2 * 251 + 250] = -0.1f; /* BLANK (resets repeat state) */
    lp1[3 * 251 + 0] = -0.1f;   /* A (must emit second A!) */

    int last_tok = -1;
    char* out = NULL;
    size_t len = 0, cap = 0;
    float conf = 0.0f;
    CHECK(qasr_ctc_decode_frames(lp1, 4, 251, 250, true, &last_tok, vocab,
                                 &out, &len, &cap, &conf), "ctc decode 1 failed");
    CHECK(strcmp(out, "AA") == 0, "expected [A,A,BLANK,A] -> AA");
    CHECK(conf > 0.8f && conf <= 1.0f, "expected realistic exp(logp) confidence");

    /* Test 2: streaming continuation [A, BLANK, B, B, BLANK, B] -> appends "BB" -> "AABB" */
    float lp2[6 * 251];
    for (int i = 0; i < 6 * 251; i++) lp2[i] = -10.0f;
    lp2[0 * 251 + 0] = -0.2f;   /* A (collapsed across step boundary because last_tok==0) */
    lp2[1 * 251 + 250] = -0.2f; /* BLANK */
    lp2[2 * 251 + 1] = -0.2f;   /* B */
    lp2[3 * 251 + 1] = -0.2f;   /* B (collapsed) */
    lp2[4 * 251 + 250] = -0.2f; /* BLANK */
    lp2[5 * 251 + 1] = -0.2f;   /* B */

    CHECK(qasr_ctc_decode_frames(lp2, 6, 251, 250, true, &last_tok, vocab,
                                 &out, &len, &cap, &conf), "ctc decode 2 failed");
    CHECK(strcmp(out, "AABB") == 0, "expected streaming collapse -> AABB");

    /* Test 3: dynamic growth past 4096 bytes */
    last_tok = -1;
    len = 0;
    if (out) out[0] = '\0';
    vocab[2] = "0123456789abcdef";
    float lp3[2 * 251];
    for (int iter = 0; iter < 300; iter++) {
        for (int i = 0; i < 2 * 251; i++) lp3[i] = -10.0f;
        lp3[0 * 251 + 2] = -0.01f;
        lp3[1 * 251 + 250] = -0.01f;
        CHECK(qasr_ctc_decode_frames(lp3, 2, 251, 250, true, &last_tok, vocab,
                                     &out, &len, &cap, NULL), "ctc dynamic growth failed");
    }
    CHECK(len == 300 * 16, "expected 4800 bytes without truncation");

    free(out);
    printf("PASS: ctc_blank_reset_and_collapse (AA, AABB, dynamic 4800B growth)\n");
}

static void test_short_buffer_reflection_safety(void) {
    Fbank fb_simd, fb_c99;
    fbank_init_ex(&fb_simd, true);
    fbank_init_ex(&fb_c99, false);

    const int sizes[] = {1, 2, 17, 119, 120, 400};
    float samples[400];
    for (int i = 0; i < 400; i++) samples[i] = sinf(0.05f * (float)i);

    float out_a[5 * FBANK_NUM_BINS];
    float out_b[5 * FBANK_NUM_BINS];

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        int n = sizes[si];
        fbank_compute_frames(&fb_simd, samples, n, 0, 5, out_a);
        fbank_compute_frames(&fb_c99, samples, n, 0, 5, out_b);
        for (int i = 0; i < 5 * FBANK_NUM_BINS; i++) {
            CHECK(isfinite(out_a[i]), "non-finite fbank output on short buffer");
            CHECK(fabs((double)out_a[i] - (double)out_b[i]) < 1e-6,
                  "SIMD vs C99 mismatch on short buffer");
        }
    }
    printf("PASS: short_buffer_reflection_safety (n=1..400)\n");
}

static void test_sliding_window_offset_invariance(void) {
    FILE* f = fopen("data/fatiha8s.raw", "rb");
    if (!f) {
        fprintf(stderr, "SKIP: data/fatiha8s.raw not found\n");
        return;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n_samples = (int)(sz / (long)sizeof(float));
    float* audio = (float*)malloc((size_t)sz);
    CHECK(audio != NULL, "malloc fatiha8s");
    size_t got = fread(audio, sizeof(float), (size_t)n_samples, f);
    fclose(f);
    CHECK((int)got == n_samples, "fread fatiha8s");

    Fbank fb;
    fbank_init(&fb);

    /* Whole-file fbank for frames [0 .. 6*48 + 61) */
    int total_frames = 5 * 48 + FBANK_CHUNK_FRAMES;
    float* full = (float*)malloc((size_t)total_frames * FBANK_NUM_BINS * sizeof(float));
    float chunk[FBANK_CHUNK_FRAMES * FBANK_NUM_BINS];

    fbank_compute_frames(&fb, audio, n_samples, 0, total_frames, full);

    double worst = 0.0;
    for (int step = 0; step < 6; step++) {
        int64_t base = (step == 0) ? 0 : (int64_t)step * 48 * 160 - 120;
        int local_len = n_samples - (int)base;
        fbank_compute_frames_offset(&fb, audio + base, local_len, base,
                                    step * 48, FBANK_CHUNK_FRAMES, false, chunk);
        const float* ref = full + (size_t)(step * 48) * FBANK_NUM_BINS;
        for (int i = 0; i < FBANK_CHUNK_FRAMES * FBANK_NUM_BINS; i++) {
            double d = fabs((double)chunk[i] - (double)ref[i]);
            if (d > worst) worst = d;
        }
    }
    CHECK(worst == 0.0, "sliding-window offset fbank must be bit-identical to whole-file");
    free(full);
    free(audio);
    printf("PASS: sliding_window_offset_invariance (max|diff| = %.3e)\n", worst);
}

int main(void) {
    test_argmax_equivalence();
    test_ctc_blank_reset_and_collapse();
    test_short_buffer_reflection_safety();
    test_sliding_window_offset_invariance();
    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("ALL UNIT TESTS PASSED\n");
    return 0;
}
