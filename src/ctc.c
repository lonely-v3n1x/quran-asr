/*
 * CTC greedy decoder for Quran ASR.
 * Separated from ONNX Runtime wiring so unit tests can link it standalone.
 */

#include "quran_asr.h"
#include "fbank.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define INITIAL_TRANSCRIPT_CAP 4096

bool qasr_ctc_decode_frames(const float* log_probs, int num_frames,
                            int vocab_size, int blank_id, bool use_avx2,
                            int* last_token_io, char* const vocab[],
                            char** out_buf, size_t* out_len, size_t* out_cap,
                            float* out_conf) {
    if (!log_probs || num_frames <= 0 || vocab_size <= 0 || !last_token_io ||
        !vocab || !out_buf || !out_len || !out_cap) {
        return false;
    }

    int prev = *last_token_io;
    double emit_prob_sum = 0.0;
    int emit_count = 0;
    double all_prob_sum = 0.0;

    for (int t = 0; t < num_frames; t++) {
        const float* frame = log_probs + (size_t)t * (size_t)vocab_size;
        int best_idx = qasr_argmax_f32(frame, vocab_size, use_avx2);
        double p = exp((double)frame[best_idx]);
        all_prob_sum += p;

        if (best_idx == blank_id) {
            /* Standard CTC: blank separates identical consecutive tokens. */
            prev = blank_id;
            continue;
        }
        if (best_idx == prev) {
            continue;
        }

        const char* token_str = vocab[best_idx] ? vocab[best_idx] : "";
        size_t token_len = strlen(token_str);

        if (*out_len + token_len + 1 > *out_cap) {
            size_t new_cap = (*out_cap == 0) ? INITIAL_TRANSCRIPT_CAP : *out_cap * 2;
            while (*out_len + token_len + 1 > new_cap) new_cap *= 2;
            char* grown = (char*)realloc(*out_buf, new_cap);
            if (!grown) return false;
            *out_buf = grown;
            *out_cap = new_cap;
        }
        if (token_len > 0) {
            memcpy(*out_buf + *out_len, token_str, token_len);
            *out_len += token_len;
        }
        (*out_buf)[*out_len] = '\0';

        prev = best_idx;
        emit_prob_sum += p;
        emit_count++;
    }

    *last_token_io = prev;
    if (out_conf) {
        if (emit_count > 0) {
            *out_conf = (float)(emit_prob_sum / (double)emit_count);
        } else {
            *out_conf = (float)(all_prob_sum / (double)num_frames);
        }
    }
    return true;
}
