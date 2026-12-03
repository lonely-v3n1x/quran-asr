/*
 * Kaldi-style filterbank extraction for the Quran ASR engine.
 * 80 mel bins, 25 ms window, 10 ms shift, povey window, dither=0, snip_edges=False.
 *
 * Matches torchaudio.compliance.kaldi.fbank with double-precision FFT,
 * power spectrum, sparse mel projection, and log compression.
 * Uses x86-64 AVX2/FMA assembly kernels when available at runtime, with a
 * portable C99 fallback.
 */

#ifndef FBANK_H
#define FBANK_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FBANK_SAMPLE_RATE 16000
#define FBANK_NUM_BINS 80
#define FBANK_WINDOW_MS 25.0f
#define FBANK_SHIFT_MS 10.0f
#define FBANK_FRAME_MS 10.0f
#define FBANK_FRAME_LEN 400     /* 25 ms * 16000 Hz */
#define FBANK_FRAME_SHIFT 160   /* 10 ms * 16000 Hz */
#define FBANK_FFT_SIZE 512      /* next pow2 >= frame_len */
#define FBANK_FFT_BINS 257      /* FFT_SIZE/2 + 1 */
#define FBANK_HALF_FFT 256      /* 512-pt real FFT via 256-pt complex FFT */
#define FBANK_MEL_WEIGHT_CAP 1024

/* A full chunk for one inference step: 61 frames needs
 * (61 - 1) * 160 + 400 = 10000 samples. */
#define FBANK_CHUNK_FRAMES 61
#define FBANK_CHUNK_SAMPLES ((FBANK_CHUNK_FRAMES - 1) * FBANK_FRAME_SHIFT + FBANK_FRAME_LEN)

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__cplusplus)
#define QASR_ALIGN32 _Alignas(32)
#elif defined(__GNUC__) || defined(__clang__)
#define QASR_ALIGN32 __attribute__((aligned(32)))
#else
#define QASR_ALIGN32
#endif

/* L1-cache-friendly (~24 KB) filterbank state. */
typedef struct Fbank {
    QASR_ALIGN32 double tw256_re[FBANK_HALF_FFT]; /* stage half at offset [half .. 2*half-1] */
    QASR_ALIGN32 double tw256_im[FBANK_HALF_FFT];
    QASR_ALIGN32 double rfft_re[FBANK_HALF_FFT / 2];
    QASR_ALIGN32 double rfft_im[FBANK_HALF_FFT / 2];
    QASR_ALIGN32 double window[FBANK_FRAME_LEN];
    QASR_ALIGN32 double mel_weights[FBANK_MEL_WEIGHT_CAP];
    uint16_t mel_start[FBANK_NUM_BINS];
    uint16_t mel_len4[FBANK_NUM_BINS];
    uint16_t mel_woff[FBANK_NUM_BINS];
    uint8_t bitrev256[FBANK_HALF_FFT];
    bool use_avx2;
    bool initialized;
} Fbank;

/* Initialize filterbank tables and detect runtime SIMD support. */
void fbank_init(Fbank* fb);

/* Initialize filterbank tables with explicit SIMD enable/disable (for testing). */
void fbank_init_ex(Fbank* fb, bool allow_simd);

/* Compute the first FBANK_CHUNK_FRAMES frames starting at sample 0. */
void fbank_compute(Fbank* fb, const float* samples, int sample_count,
                   float output[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS]);

/* Frame-addressable variant reproducing torchaudio's whole-file semantics.
 *
 * Computes absolute frames [first_frame, first_frame + frame_count) of the
 * signal `samples[0..sample_count)`, where frame k covers samples
 * [k*160 - 120, k*160 + 280) and out-of-range sample indices are resolved
 * with torchaudio's reflection padding (left: s[-1-i], right: s[2n-1-i]). */
void fbank_compute_frames(Fbank* fb, const float* samples, int sample_count,
                          int first_frame, int frame_count, float* output);

/* Offset-aware frame computation for sliding-window buffers.
 *
 * `samples[0..sample_count)` represents absolute sample indices
 * `[base_sample, base_sample + sample_count)`. Left boundary reflection is
 * applied at absolute index 0 (requiring `base_sample == 0` for frame 0);
 * right boundary reflection is applied at `total_samples` when `reflect_right`
 * is true (used during end-of-stream flush). */
void fbank_compute_frames_offset(Fbank* fb, const float* samples, int sample_count,
                                 int64_t base_sample, int first_frame,
                                 int frame_count, bool reflect_right, float* output);

/* Runtime-dispatched float32 argmax (first occurrence wins on ties). */
int qasr_argmax_f32(const float* data, int n, bool use_avx2);

#ifdef __cplusplus
}
#endif

#endif /* FBANK_H */
