/*
 * Kaldi-style filterbank: optimized C99 + runtime-dispatched AVX2/FMA implementation.
 * Matches torchaudio.compliance.kaldi.fbank with:
 *   num_mel_bins=80, frame_length=25.0, frame_shift=10.0,
 *   sample_frequency=16000, dither=0.0, snip_edges=False, window_type="povey"
 *
 * Uses a 256-point double-precision complex FFT to compute the 512-point real FFT
 * (2x less FFT work), precomputed twiddles & bit-reversal, fast interior-frame
 * reads, and a sparse SIMD-aligned mel filterbank table.
 */

#include "fbank.h"
#include "fbank_tables.inc"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define EPSILON 1.1920929e-7 /* float32 epsilon */

#if defined(__x86_64__) && defined(QASR_HAS_AVX2_ASM)
extern void fbank_fft256_avx2(double* re, double* im,
                              const double* tw_re, const double* tw_im);
extern void fbank_mel_dot_avx2(const double* power, const double* mel_weights,
                               const uint16_t* mel_start, const uint16_t* mel_len4,
                               const uint16_t* mel_woff, double* out_energies);
extern int qasr_argmax_f32_avx2(const float* data, int n);
#endif

static bool detect_avx2_fma(void) {
#if defined(__x86_64__) && defined(QASR_HAS_AVX2_ASM)
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

void fbank_init_ex(Fbank* fb, bool allow_simd) {
    if (!fb) return;
    memset(fb, 0, sizeof(*fb));

    /* Preconvert Povey window to double for zero-conversion inner loops. */
    for (int i = 0; i < FBANK_FRAME_LEN; i++) {
        fb->window[i] = (double)FBANK_POVEY_WINDOW[i];
    }

    /* 8-bit bit-reversal table for 256-point complex FFT. */
    for (int i = 0; i < FBANK_HALF_FFT; i++) {
        uint8_t r = 0;
        int x = i;
        for (int b = 0; b < 8; b++) {
            r = (uint8_t)((r << 1) | (x & 1));
            x >>= 1;
        }
        fb->bitrev256[i] = r;
    }

    /* Stage twiddles for 256-pt radix-2 FFT: stage `half` lives at [half .. 2*half-1]. */
    for (int half = 1; half < FBANK_HALF_FFT; half <<= 1) {
        double ang_step = -M_PI / (double)half;
        for (int j = 0; j < half; j++) {
            double ang = ang_step * (double)j;
            fb->tw256_re[half + j] = cos(ang);
            fb->tw256_im[half + j] = sin(ang);
        }
    }

    /* Real-FFT 512->256 unpack twiddles for k = 0..127. */
    for (int k = 0; k < FBANK_HALF_FFT / 2; k++) {
        double ang = -2.0 * M_PI * (double)k / (double)FBANK_FFT_SIZE;
        fb->rfft_re[k] = cos(ang);
        fb->rfft_im[k] = sin(ang);
    }

    /* Pack sparse mel filterbank rows into 4-wide aligned segments. */
    uint16_t woff = 0;
    for (int mb = 0; mb < FBANK_NUM_BINS; mb++) {
        int first = -1, last = -1;
        for (int k = 0; k < FBANK_FFT_BINS; k++) {
            if (FBANK_MEL_FILTERS[mb][k] != 0.0f) {
                if (first < 0) first = k;
                last = k;
            }
        }
        if (first < 0) {
            fb->mel_start[mb] = 0;
            fb->mel_len4[mb] = 4;
            fb->mel_woff[mb] = woff;
            woff += 4;
            continue;
        }
        int span = last - first + 1;
        int len4 = (span + 3) & ~3;
        assert((size_t)woff + (size_t)len4 <= FBANK_MEL_WEIGHT_CAP);

        fb->mel_start[mb] = (uint16_t)first;
        fb->mel_len4[mb] = (uint16_t)len4;
        fb->mel_woff[mb] = woff;

        for (int k = 0; k < span; k++) {
            fb->mel_weights[woff + k] = (double)FBANK_MEL_FILTERS[mb][first + k];
        }
        /* Trailing padding elements are already 0.0 from memset. */
        woff = (uint16_t)(woff + len4);
    }

    fb->use_avx2 = allow_simd && detect_avx2_fma();
    fb->initialized = true;
}

void fbank_init(Fbank* fb) {
    if (!fb || fb->initialized) return;
    fbank_init_ex(fb, true);
}

/* Safe reflection indexing for arbitrary buffer length n >= 1. */
static inline float reflect_sample(const float* s, int n, int idx) {
    if (n <= 1) return s[0];
    while (idx < 0 || idx >= n) {
        if (idx < 0) {
            idx = -1 - idx;
        } else {
            idx = 2 * n - 1 - idx;
        }
    }
    return s[idx];
}

/* Portable C99 fallback for 256-pt complex radix-2 FFT. */
static void fft256_c99(double* re, double* im,
                       const double* tw_re, const double* tw_im) {
    for (int half = 1; half < FBANK_HALF_FFT; half <<= 1) {
        int len = half << 1;
        const double* tr = tw_re + half;
        const double* ti = tw_im + half;
        for (int i = 0; i < FBANK_HALF_FFT; i += len) {
            for (int j = 0; j < half; j++) {
                int a = i + j;
                int b = a + half;
                double wr = tr[j], wi = ti[j];
                double br = re[b], bi = im[b];
                double vr = br * wr - bi * wi;
                double vi = br * wi + bi * wr;
                double ur = re[a], ui = im[a];
                re[a] = ur + vr;
                im[a] = ui + vi;
                re[b] = ur - vr;
                im[b] = ui - vi;
            }
        }
    }
}

/* Portable C99 fallback for sparse mel dot product. */
static void mel_dot_c99(const Fbank* fb, const double* power, double* out_energies) {
    for (int mb = 0; mb < FBANK_NUM_BINS; mb++) {
        const double* p = power + fb->mel_start[mb];
        const double* w = fb->mel_weights + fb->mel_woff[mb];
        int len4 = fb->mel_len4[mb];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int k = 0; k < len4; k += 4) {
            s0 += p[k]     * w[k];
            s1 += p[k + 1] * w[k + 1];
            s2 += p[k + 2] * w[k + 2];
            s3 += p[k + 3] * w[k + 3];
        }
        out_energies[mb] = (s0 + s1) + (s2 + s3);
    }
}

/* Compute one frame's 80 log-mel energies from buffer-local sample `start`. */
static void fbank_frame_at(const Fbank* fb, const float* samples, int sample_count,
                           int start, bool reflect_left, bool reflect_right,
                           float* out_mel) {
    double buf[FBANK_FRAME_LEN];
    QASR_ALIGN32 double re[FBANK_HALF_FFT];
    QASR_ALIGN32 double im[FBANK_HALF_FFT];
    QASR_ALIGN32 double power[FBANK_FFT_BINS + 4];
    QASR_ALIGN32 double energies[FBANK_NUM_BINS];

    /* 1. Gather 400 samples (fast direct copy when interior) + DC mean. */
    double mean = 0.0;
    if (start >= 0 && start + FBANK_FRAME_LEN <= sample_count) {
        const float* src = samples + start;
        for (int i = 0; i < FBANK_FRAME_LEN; i++) {
            double v = (double)src[i];
            buf[i] = v;
            mean += v;
        }
    } else {
        for (int i = 0; i < FBANK_FRAME_LEN; i++) {
            int idx = start + i;
            float s;
            if (idx >= 0 && idx < sample_count) {
                s = samples[idx];
            } else if ((idx < 0 && reflect_left) || (idx >= sample_count && reflect_right)) {
                s = reflect_sample(samples, sample_count, idx);
            } else {
                /* Fallback clamp if caller lacked history/tail */
                s = (idx < 0) ? samples[0] : samples[sample_count - 1];
            }
            double v = (double)s;
            buf[i] = v;
            mean += v;
        }
    }
    mean /= (double)FBANK_FRAME_LEN;

    /* 2. Remove DC offset, preemphasis (0.97), Povey window, and pack directly
     *    into bit-reversed 256-pt complex FFT arrays: z[k] = x[2k] + i*x[2k+1].
     *    Samples 400..511 are zero-padded. */
    double prev = buf[0] - mean;
    double x0 = (prev - 0.97 * prev) * fb->window[0];
    double x1 = ((buf[1] - mean) - 0.97 * prev) * fb->window[1];
    prev = buf[1] - mean;

    re[fb->bitrev256[0]] = x0;
    im[fb->bitrev256[0]] = x1;

    for (int k = 1; k < FBANK_FRAME_LEN / 2; k++) {
        double c0 = buf[2 * k] - mean;
        double y0 = (c0 - 0.97 * prev) * fb->window[2 * k];
        double c1 = buf[2 * k + 1] - mean;
        double y1 = (c1 - 0.97 * c0) * fb->window[2 * k + 1];
        prev = c1;
        uint8_t br = fb->bitrev256[k];
        re[br] = y0;
        im[br] = y1;
    }
    for (int k = FBANK_FRAME_LEN / 2; k < FBANK_HALF_FFT; k++) {
        uint8_t br = fb->bitrev256[k];
        re[br] = 0.0;
        im[br] = 0.0;
    }

    /* 3. 256-pt complex FFT. */
#if defined(__x86_64__) && defined(QASR_HAS_AVX2_ASM)
    if (fb->use_avx2) {
        fbank_fft256_avx2(re, im, fb->tw256_re, fb->tw256_im);
    } else
#endif
    {
        fft256_c99(re, im, fb->tw256_re, fb->tw256_im);
    }

    /* 4. Unpack 512-pt real-FFT power spectrum |X[0..256]|^2. */
    double dc = re[0] + im[0];
    double nyq = re[0] - im[0];
    power[0] = dc * dc;
    power[256] = nyq * nyq;
    power[128] = re[128] * re[128] + im[128] * im[128];

    for (int k = 1; k < FBANK_HALF_FFT / 2; k++) {
        int m = FBANK_HALF_FFT - k;
        double rk = re[k], ik = im[k];
        double rm = re[m], im_m = im[m];

        double a_re = 0.5 * (rk + rm);
        double a_im = 0.5 * (ik - im_m);
        double b_re = 0.5 * (ik + im_m);
        double b_im = -0.5 * (rk - rm);

        double wr = fb->rfft_re[k];
        double wi = fb->rfft_im[k];
        double t_re = b_re * wr - b_im * wi;
        double t_im = b_re * wi + b_im * wr;

        double xk_re = a_re + t_re;
        double xk_im = a_im + t_im;
        double xm_re = a_re - t_re;
        double xm_im = a_im - t_im;

        power[k] = xk_re * xk_re + xk_im * xk_im;
        power[m] = xm_re * xm_re + xm_im * xm_im;
    }
    power[257] = 0.0;
    power[258] = 0.0;
    power[259] = 0.0;
    power[260] = 0.0;

    /* 5. Sparse mel filterbank projection + log compression. */
#if defined(__x86_64__) && defined(QASR_HAS_AVX2_ASM)
    if (fb->use_avx2) {
        fbank_mel_dot_avx2(power, fb->mel_weights, fb->mel_start,
                           fb->mel_len4, fb->mel_woff, energies);
    } else
#endif
    {
        mel_dot_c99(fb, power, energies);
    }

    for (int mb = 0; mb < FBANK_NUM_BINS; mb++) {
        double e = energies[mb];
        if (e < EPSILON) e = EPSILON;
        out_mel[mb] = (float)log(e);
    }
}

void fbank_compute_frames_offset(Fbank* fb, const float* samples, int sample_count,
                                 int64_t base_sample, int first_frame,
                                 int frame_count, bool reflect_right, float* output) {
    if (!fb || !samples || !output || sample_count <= 0 || frame_count <= 0) return;
    if (!fb->initialized) fbank_init(fb);

    const int left_pad = FBANK_FRAME_LEN / 2 - FBANK_FRAME_SHIFT / 2; /* 120 */
    const bool reflect_left = (base_sample == 0);

    for (int t = 0; t < frame_count; t++) {
        int64_t abs_start = (int64_t)(first_frame + t) * FBANK_FRAME_SHIFT - left_pad;
        int local_start = (int)(abs_start - base_sample);
        fbank_frame_at(fb, samples, sample_count, local_start,
                       reflect_left, reflect_right,
                       output + (size_t)t * FBANK_NUM_BINS);
    }
}

void fbank_compute_frames(Fbank* fb, const float* samples, int sample_count,
                          int first_frame, int frame_count, float* output) {
    fbank_compute_frames_offset(fb, samples, sample_count, 0,
                                first_frame, frame_count, true, output);
}

void fbank_compute(Fbank* fb, const float* samples, int sample_count,
                   float output[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS]) {
    fbank_compute_frames(fb, samples, sample_count, 0,
                         FBANK_CHUNK_FRAMES, &output[0][0]);
}

int qasr_argmax_f32(const float* data, int n, bool use_avx2) {
    if (!data || n <= 1) return 0;
#if defined(__x86_64__) && defined(QASR_HAS_AVX2_ASM)
    if (use_avx2) {
        return qasr_argmax_f32_avx2(data, n);
    }
#else
    (void)use_avx2;
#endif
    float best_val = data[0];
    int best_idx = 0;
    for (int i = 1; i < n; i++) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return best_idx;
}
