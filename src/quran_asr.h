/*
 * Quran ASR Engine Header
 * Streaming CTC decoder for Arabic Quran recitation
 * Uses ONNX Runtime C API with zipformer2 int8 model
 */

#ifndef QURAN_ASR_H
#define QURAN_ASR_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QURAN_ASR_VERSION "0.1.0"

/* Configuration */
#define MAX_TOKENS 256
#define MAX_PHONEMES 256
#define MAX_CHUNK_FRAMES 61
#define FBANK_BINS 80
#define T_ADVANCE 48
#define BLANK_ID 250

/* ASR Engine State */
typedef struct QuranAsr QuranAsr;

/* Callback for partial results */
typedef void (*QuranAsrPartialCb)(const char* text, float confidence, void* user_data);
typedef void (*QuranAsrFinalCb)(const char* text, void* user_data);

/* Initialize ASR engine
 * model_path: path to .onnx streaming model
 * tokens_path: path to tokens.txt
 * Returns: engine handle or NULL on failure
 */
QuranAsr* quran_asr_init(const char* model_path, const char* tokens_path);

/* Free engine resources */
void quran_asr_free(QuranAsr* asr);

/* Process audio chunk (16 kHz mono float32)
 * samples: audio samples
 * count: number of samples
 * Returns: true if a new partial result is available
 */
bool quran_asr_process(QuranAsr* asr, const float* samples, int count);

/* Set callback for partial results */
void quran_asr_set_partial_cb(QuranAsr* asr, QuranAsrPartialCb cb, void* user_data);

/* Set callback for final result */
void quran_asr_set_final_cb(QuranAsr* asr, QuranAsrFinalCb cb, void* user_data);

/* Reset decoding state */
void quran_asr_reset(QuranAsr* asr);

/* Get current transcript (partial) */
const char* quran_asr_get_transcript(QuranAsr* asr);

/* Get number of completed inference steps */
int quran_asr_get_step_count(QuranAsr* asr);

/* Get current audio buffer length (samples accumulated) */
int quran_asr_get_audio_len(QuranAsr* asr);

/* Last error string for the engine (never NULL, "" when OK).
 * Thread-unsafe: copy it if you need it across calls. */
const char* quran_asr_last_error(QuranAsr* asr);

/* Library version string (QURAN_ASR_VERSION). */
const char* quran_asr_version(void);

#ifdef __cplusplus
}
#endif

#endif