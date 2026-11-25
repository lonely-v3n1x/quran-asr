/*
 * Quran ASR Engine Header
 * Streaming CTC decoder for Arabic Quran recitation
 * Uses ONNX Runtime C API with zipformer2 int8 model
 */

#ifndef QURAN_ASR_H
#define QURAN_ASR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QURAN_ASR_VERSION "0.2.0"

/* Configuration constants */
#define MAX_TOKENS 256
#define MAX_PHONEMES 256
#define MAX_CHUNK_FRAMES 61
#define FBANK_BINS 80
#define T_ADVANCE 48
#define BLANK_ID 250

/* Engine initialization configuration */
typedef struct QuranAsrConfig {
    const char* model_path;   /* path to .onnx streaming model */
    const char* tokens_path;  /* path to tokens.txt */
    int intra_op_threads;     /* 0 or 1 -> 1 (deterministic default) */
    int inter_op_threads;     /* 0 or 1 -> 1 */
} QuranAsrConfig;

/* Opaque ASR Engine State */
typedef struct QuranAsr QuranAsr;

/* Callbacks */
typedef void (*QuranAsrPartialCb)(const char* text, float confidence, void* user_data);
typedef void (*QuranAsrFinalCb)(const char* text, void* user_data);
typedef void (*QuranAsrLogProbCb)(const float* log_probs, int num_frames,
                                  int vocab_size, int step, void* user_data);

/* Initialize ASR engine with deterministic single-threaded defaults.
 * Returns engine handle or NULL on failure (check quran_asr_last_error(NULL)). */
QuranAsr* quran_asr_init(const char* model_path, const char* tokens_path);

/* Initialize ASR engine with explicit configuration. */
QuranAsr* quran_asr_init_ex(const QuranAsrConfig* cfg);

/* Free engine resources */
void quran_asr_free(QuranAsr* asr);

/* Process audio chunk (16 kHz mono float32).
 * Accepts any chunk size and runs all newly completed inference steps.
 * Returns true if one or more inference steps completed. */
bool quran_asr_process(QuranAsr* asr, const float* samples, int count);

/* Flush any trailing partial audio (< 10 000 samples) at end-of-stream using
 * boundary reflection, decode it, and invoke the final callback if set.
 * Returns true if an extra flush step ran (or final_cb fired). */
bool quran_asr_flush(QuranAsr* asr);

/* Set callback for partial results (invoked after each completed step) */
void quran_asr_set_partial_cb(QuranAsr* asr, QuranAsrPartialCb cb, void* user_data);

/* Set callback for final result (invoked by quran_asr_flush) */
void quran_asr_set_final_cb(QuranAsr* asr, QuranAsrFinalCb cb, void* user_data);

/* Set optional callback for raw 25 Hz log-probabilities per step */
void quran_asr_set_logprob_cb(QuranAsr* asr, QuranAsrLogProbCb cb, void* user_data);

/* Reset decoding state for a new stream without reloading the model */
void quran_asr_reset(QuranAsr* asr);

/* Get current transcript (NUL-terminated UTF-8) */
const char* quran_asr_get_transcript(const QuranAsr* asr);

/* Get number of completed inference steps */
int quran_asr_get_step_count(const QuranAsr* asr);

/* Get total audio samples fed so far (clamped to int for legacy callers) */
int quran_asr_get_audio_len(const QuranAsr* asr);

/* Get exact 64-bit total audio samples fed so far */
int64_t quran_asr_get_total_samples(const QuranAsr* asr);

/* Timing diagnostics from the most recent completed step (milliseconds) */
double quran_asr_get_last_fbank_ms(const QuranAsr* asr);
double quran_asr_get_last_inference_ms(const QuranAsr* asr);

/* Last error string (never NULL, "" when OK).
 * Pass NULL to retrieve the last initialization failure message. */
const char* quran_asr_last_error(const QuranAsr* asr);

/* Library version string (QURAN_ASR_VERSION). */
const char* quran_asr_version(void);

/* Pure CTC greedy collapse helper over [num_frames x vocab_size] log_probs.
 * Exposed for unit testing and reuse; updates *last_token_io, appends UTF-8
 * tokens into a dynamically allocated buffer (*out_buf, *out_len, *out_cap),
 * and optionally writes mean top-1 probability into *out_conf. */
bool qasr_ctc_decode_frames(const float* log_probs, int num_frames,
                            int vocab_size, int blank_id, bool use_avx2,
                            int* last_token_io, char* const vocab[],
                            char** out_buf, size_t* out_len, size_t* out_cap,
                            float* out_conf);

#ifdef __cplusplus
}
#endif

#endif /* QURAN_ASR_H */
