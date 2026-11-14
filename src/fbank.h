/*
 * Kaldi-style filterbank extraction for the Quran ASR app.
 * 80 mel bins, 25 ms window, 10 ms shift, povey window, dither=0, snip_edges=False.
 *
 * This is a careful C port of torchaudio.compliance.kaldi.fbank for the
 * specific parameters the zipformer streaming model expects.
 */

#ifndef FBANK_H
#define FBANK_H

#include <stdint.h>
#include <stdbool.h>

#define FBANK_SAMPLE_RATE 16000
#define FBANK_NUM_BINS 80
#define FBANK_WINDOW_MS 25.0f
#define FBANK_SHIFT_MS 10.0f
#define FBANK_FRAME_MS 10.0f
#define FBANK_FRAME_LEN 400     // 25ms * 16000
#define FBANK_FRAME_SHIFT 160   // 10ms * 16000
#define FBANK_FFT_SIZE 512      // next pow2 >= frame_len
#define FBANK_FFT_BINS 257      // FFT_SIZE/2 + 1

// A full chunk for one inference step: 61 frames needs
// (61 - 1) * 160 + 400 = 10000 samples
#define FBANK_CHUNK_FRAMES 61
#define FBANK_CHUNK_SAMPLES ((FBANK_CHUNK_FRAMES - 1) * FBANK_FRAME_SHIFT + FBANK_FRAME_LEN)

typedef struct {
    float window[FBANK_FRAME_LEN];              // povey window
    float mel_filters[FBANK_NUM_BINS][FBANK_FFT_BINS]; // mel filterbank
    float fft_weights_re[FBANK_FFT_BINS][FBANK_FFT_SIZE];
    float fft_weights_im[FBANK_FFT_BINS][FBANK_FFT_SIZE];
    bool initialized;
} Fbank;

void fbank_init(Fbank* fb);
void fbank_compute(Fbank* fb, const float* samples, int sample_count,
                   float output[FBANK_CHUNK_FRAMES][FBANK_NUM_BINS]);

/* Frame-addressable variant that reproduces torchaudio's whole-file semantics.
 *
 * Computes absolute frames [first_frame, first_frame + frame_count) of the
 * signal `samples[0..sample_count)`, where frame k covers samples
 * [k*160 - 120, k*160 + 280) and out-of-range sample indices are resolved
 * with torchaudio's reflection padding (left: s[-1-i], right: s[2n-1-i]).
 *
 * Because only the true file boundary is reflected, this yields exactly the
 * same values as computing fbank over the entire file and then slicing the
 * window -- which is what decode_ref.py does. `output` holds
 * frame_count * FBANK_NUM_BINS floats, row-major. */
void fbank_compute_frames(Fbank* fb, const float* samples, int sample_count,
                          int first_frame, int frame_count, float* output);

#endif