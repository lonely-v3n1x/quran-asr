/*
 * Kaldi-style filterbank: C implementation.
 * Matches torchaudio.compliance.kaldi.fbank with:
 *   num_mel_bins=80, frame_length=25.0, frame_shift=10.0,
 *   sample_frequency=16000, dither=0.0, snip_edges=False, window_type="povey"
 *
 * Includes preemphasis (0.97), remove_dc_offset (True), raw_energy (True),
 * use_power (True), use_log_fbank (True), use_energy (False).
 *
 * The mel filterbank and povey window are precomputed in fbank_tables.inc.
 * Uses in-place iterative radix-2 FFT (512-point) for the power spectrum.
 */

#include "fbank.h"
#include "fbank_tables.inc"
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define M_PI 3.14159265358979323846
#define EPSILON 1.1920929e-7f  /* float32 epsilon */

void fbank_init(Fbank* fb) {
    if (fb->initialized) return;
    memcpy(fb->window, FBANK_POVEY_WINDOW, sizeof(fb->window));
    memcpy(fb->mel_filters, FBANK_MEL_FILTERS, sizeof(fb->mel_filters));
    fb->initialized = true;
}

/* Pre-emphasis: y[n] = x[n] - coeff * x[n-1], with x[-1] = x[0] */
static void preemphasis(float* x, int n, float coeff) {
    for (int i = n - 1; i > 0; i--) {
        x[i] -= coeff * x[i - 1];
    }
    x[0] -= coeff * x[0];
}

/* In-place iterative radix-2 FFT, n = 2^k.
 * re/im: arrays of length n.
 */
static void fft_radix2(float* re, float* im, int n) {
    /* Bit-reversal permutation */
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    /* Butterfly stages */
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * M_PI / (float)len;
        float wlen_re = cosf(ang), wlen_im = sinf(ang);
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < half; j++) {
                int a = i + j;
                int b = i + j + half;
                float u_re = re[a], u_im = im[a];
                float v_re = re[b] * w_re - im[b] * w_im;
                float v_im = re[b] * w_im + im[b] * w_re;
                re[a] = u_re + v_re; im[a] = u_im + v_im;
                re[b] = u_re - v_re; im[b] = u_im - v_im;
                /* w *= wlen */
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                float nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re; w_im = nw_im;
            }
        }
    }
}

/* Resolve a (possibly out-of-range) sample index with torchaudio snip_edges=False
 * reflection padding:
 *   padded = [s[119..0], s[0..n-1], s[n-1..0]]
 * so absolute index -1-(-120)=119 maps to s[119], matching pad_left[i]=s[119-i]. */
static inline float reflect_sample(const float* s, int n, int idx) {
    if (idx < 0)      return s[-1 - idx];
    if (idx >= n)     return s[2 * n - 1 - idx];
    return s[idx];
}

/* Double-precision radix-2 FFT. torchaudio's CPU rfft (pocketfft) accumulates
 * in float32 but with a different algorithm/ordering, so a float32 radix-2 here
 * leaves ~1e-3 relative error on the smallest mel bins -- which the int8 model
 * then amplifies to ~0.4 in log-prob space. Accumulating in double makes this
 * side effectively exact, leaving only torch's own rounding (~1e-7). */
static void fft_radix2_d(double* re, double* im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * 3.14159265358979323846 / (double)len;
        double wlen_re = cos(ang), wlen_im = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            double w_re = 1.0, w_im = 0.0;
            for (int j = 0; j < half; j++) {
                int a = i + j, b = i + j + half;
                double u_re = re[a], u_im = im[a];
                double v_re = re[b] * w_re - im[b] * w_im;
                double v_im = re[b] * w_im + im[b] * w_re;
                re[a] = u_re + v_re; im[a] = u_im + v_im;
                re[b] = u_re - v_re; im[b] = u_im - v_im;
                double nw_re = w_re * wlen_re - w_im * wlen_im;
                double nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re; w_im = nw_im;
            }
        }
    }
}

/* Compute one frame's 80 log-mel energies from absolute sample `start`. */
static void fbank_frame_at(Fbank* fb, const float* samples, int sample_count,
                           int start, float* out_mel) {
    double re[FBANK_FFT_SIZE], im[FBANK_FFT_SIZE];
    double power[FBANK_FFT_BINS];
    double buf[FBANK_FRAME_LEN];

    /* remove_dc_offset over the 400-sample frame, then preemphasis, then window.
     * torchaudio order: remove_dc_offset -> preemphasis -> window -> FFT -> |.|^2 */
    double mean = 0.0;
    for (int i = 0; i < FBANK_FRAME_LEN; i++) {
        buf[i] = (double)reflect_sample(samples, sample_count, start + i);
        mean += buf[i];
    }
    mean /= (double)FBANK_FRAME_LEN;
    for (int i = 0; i < FBANK_FRAME_LEN; i++) buf[i] -= mean;

    /* preemphasis 0.97 with x[-1] = x[0] (mirrors the original preemphasis()) */
    for (int i = FBANK_FRAME_LEN - 1; i > 0; i--) {
        buf[i] -= 0.97 * buf[i - 1];
    }
    buf[0] -= 0.97 * buf[0];

    for (int i = 0; i < FBANK_FRAME_LEN; i++) buf[i] *= (double)fb->window[i];

    /* zero-pad to 512 and run the radix-2 FFT */
    for (int i = 0; i < FBANK_FRAME_LEN; i++) { re[i] = buf[i]; im[i] = 0.0; }
    for (int i = FBANK_FRAME_LEN; i < FBANK_FFT_SIZE; i++) { re[i] = 0.0; im[i] = 0.0; }

    fft_radix2_d(re, im, FBANK_FFT_SIZE);
    for (int k = 0; k < FBANK_FFT_BINS; k++) {
        power[k] = re[k] * re[k] + im[k] * im[k];
    }

    for (int mb = 0; mb < FBANK_NUM_BINS; mb++) {
        double sum = 0.0;
        for (int k = 0; k < FBANK_FFT_BINS; k++) {
            sum += power[k] * (double)fb->mel_filters[mb][k];
        }
        out_mel[mb] = (float)log(fmax(sum, (double)EPSILON));
    }
}

void fbank_compute_frames(Fbank* fb, const float* samples, int sample_count,
                          int first_frame, int frame_count, float* output) {
    if (!fb->initialized) fbank_init(fb);
    if (sample_count <= 0 || frame_count <= 0) return;

    /* torchaudio snip_edges=False: the frame grid is offset so that frame k is
     * centred on sample k*shift, i.e. it spans absolute samples
     * [k*shift - (window/2 - shift/2), k*shift + ...) = [k*160 - 120, k*160 + 280).
     * Dropping this -120 offset shifts every frame by 120 samples and makes the
     * features disagree with kaldi.fbank even though the FFT is correct. */
    const int left_pad = FBANK_FRAME_LEN / 2 - FBANK_FRAME_SHIFT / 2; /* 120 */

    for (int t = 0; t < frame_count; t++) {
        int start = (first_frame + t) * FBANK_FRAME_SHIFT - left_pad;
        fbank_frame_at(fb, samples, sample_count, start,
                       output + (size_t)t * FBANK_NUM_BINS);
    }
}

void fbank_compute(Fbank* fb, const float* samples, int sample_count,
                    float output[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS]) {
    if (!fb->initialized) fbank_init(fb);

    int window_size = FBANK_FRAME_LEN;    /* 400 */
    int window_shift = FBANK_FRAME_SHIFT; /* 160 */
    int pad = window_size / 2 - window_shift / 2;  /* 120 - matches torchaudio snip_edges=False */

    /* Build padded waveform: [reflected_left | original | reflected_right]
     * torchaudio's _get_strided:
     *   reversed_waveform = flip(waveform)
     *   pad_left = reversed_waveform[-pad:] = first 120 samples of original, reversed
     *   pad_right = reversed_waveform = entire original reversed
     *   padded = cat([pad_left, waveform, pad_right]) */
    int padded_len = sample_count + pad + sample_count;
    float* padded = (float*)malloc(padded_len * sizeof(float));

    /* Left pad: first 120 samples of original, reversed (indices 119 down to 0) */
    for (int i = 0; i < pad; i++) padded[i] = samples[pad - 1 - i];
    /* Original waveform */
    memcpy(padded + pad, samples, sample_count * sizeof(float));
    /* Right pad: entire original reversed (indices sample_count-1 down to 0) */
    for (int i = 0; i < sample_count; i++) padded[pad + sample_count + i] = samples[sample_count - 1 - i];

    float re[FBANK_FFT_SIZE], im[FBANK_FFT_SIZE];
    float power[FBANK_FFT_BINS];

    /* Torchaudio produces 63 frames for 10000 samples with snip_edges=False.
     * The reference decoder uses frames [0:61] (ptr=0).
     * We replicate by starting at frame index 0. */
    const int frame_offset = 0;

    for (int t = 0; t < FBANK_CHUNK_FRAMES; t++) {
        int start = (t + frame_offset) * window_shift;

        /* Extract frame, zero-pad to FFT_SIZE */
        for (int i = 0; i < window_size; i++) re[i] = padded[start + i];
        for (int i = window_size; i < FBANK_FFT_SIZE; i++) re[i] = 0.0f;
        for (int i = 0; i < FBANK_FFT_SIZE; i++) im[i] = 0.0f;

        /* remove_dc_offset */
        float mean = 0.0f;
        for (int i = 0; i < window_size; i++) mean += re[i];
        mean /= (float)window_size;
        for (int i = 0; i < window_size; i++) re[i] -= mean;

        /* preemphasis (0.97) */
        preemphasis(re, window_size, 0.97f);

        /* Apply povey window */
        for (int i = 0; i < window_size; i++) re[i] *= fb->window[i];

        /* FFT + power spectrum: torchaudio does rfft().abs().pow(2) == re^2+im^2 */
        fft_radix2(re, im, FBANK_FFT_SIZE);
        for (int k = 0; k < FBANK_FFT_BINS; k++) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        /* Mel filterbank over raw powers, then clamp+log */
        for (int mb = 0; mb < FBANK_NUM_BINS; mb++) {
            float sum = 0.0f;
            for (int k = 0; k < FBANK_FFT_BINS; k++) {
                sum += power[k] * fb->mel_filters[mb][k];
            }
            output[t][mb] = logf(fmaxf(sum, EPSILON));
        }
    }

    free(padded);
}
