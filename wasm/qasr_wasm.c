/*
 * WebAssembly exports wrapping Quran ASR's C99 DSP, CTC, Shazam Tracker,
 * and Reciter Tutor modules for 100% offline browser & Node execution.
 */

#include "fbank.h"
#include "quran_asr.h"
#include "quran_tracker.h"
#include "quran_tutor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __wasm__
#define WASM_EXPORT(name) __attribute__((export_name(#name)))
#else
#define WASM_EXPORT(name)
#endif

static Fbank g_fbank;
static char* g_vocab[MAX_TOKENS];
static char* g_transcript = NULL;
static size_t g_transcript_len = 0;
static size_t g_transcript_cap = 0;
static int g_last_token = -1;
static float g_last_conf = 0.0f;

static QuranTracker* g_tracker = NULL;
static char g_json_buf[32768];

static char* wasm_strdup_n(const char* s, size_t n) {
    char* p = (char*)malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static size_t json_esc(char* out, size_t pos, size_t cap, const char* s) {
    if (pos < cap) out[pos] = '"';
    pos++;
    for (const char* p = s ? s : ""; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') {
            if (pos + 2 < cap) { out[pos] = '\\'; out[pos + 1] = (char)c; }
            pos += 2;
        } else if (c >= 0x20) {
            if (pos + 1 < cap) out[pos] = (char)c;
            pos++;
        }
    }
    if (pos < cap) out[pos] = '"';
    pos++;
    return pos;
}

WASM_EXPORT(qasr_wasm_alloc)
void* qasr_wasm_alloc(size_t bytes) {
    return malloc(bytes ? bytes : 1);
}

WASM_EXPORT(qasr_wasm_free)
void qasr_wasm_free(void* p) {
    free(p);
}

WASM_EXPORT(qasr_wasm_fbank_init)
void qasr_wasm_fbank_init(void) {
    fbank_init_ex(&g_fbank, false);
}

WASM_EXPORT(qasr_wasm_fbank_compute_frames)
void qasr_wasm_fbank_compute_frames(const float* samples, int sample_count,
                                    int first_frame, int frame_count,
                                    float* output) {
    if (!g_fbank.initialized) fbank_init_ex(&g_fbank, false);
    fbank_compute_frames(&g_fbank, samples, sample_count, first_frame, frame_count, output);
}

WASM_EXPORT(qasr_wasm_ctc_init)
int qasr_wasm_ctc_init(const char* tokens_utf8) {
    if (!tokens_utf8) return 0;
    for (int i = 0; i < MAX_TOKENS; i++) {
        free(g_vocab[i]);
        g_vocab[i] = NULL;
    }

    const char* p = tokens_utf8;
    while (*p) {
        const char* line_end = strchr(p, '\n');
        size_t len = line_end ? (size_t)(line_end - p) : strlen(p);
        while (len > 0 && (p[len - 1] == '\r' || p[len - 1] == ' ')) len--;
        if (len > 0) {
            const char* sp = NULL;
            for (size_t k = len; k > 0; k--) {
                if (p[k - 1] == ' ') { sp = p + (k - 1); break; }
            }
            if (sp && sp > p) {
                int id = atoi(sp + 1);
                if (id >= 0 && id < MAX_TOKENS) {
                    g_vocab[id] = wasm_strdup_n(p, (size_t)(sp - p));
                }
            }
        }
        p = line_end ? (line_end + 1) : (p + len);
    }
    if (!g_vocab[BLANK_ID]) g_vocab[BLANK_ID] = wasm_strdup_n("", 0);

    if (!g_transcript) {
        g_transcript_cap = 4096;
        g_transcript = (char*)malloc(g_transcript_cap);
    }
    if (g_transcript) g_transcript[0] = '\0';
    g_transcript_len = 0;
    g_last_token = -1;
    g_last_conf = 0.0f;
    return 1;
}

WASM_EXPORT(qasr_wasm_ctc_reset)
void qasr_wasm_ctc_reset(void) {
    g_transcript_len = 0;
    if (g_transcript) g_transcript[0] = '\0';
    g_last_token = -1;
    g_last_conf = 0.0f;
}

WASM_EXPORT(qasr_wasm_ctc_step)
const char* qasr_wasm_ctc_step(const float* log_probs, int num_frames, int vocab_size) {
    qasr_ctc_decode_frames(log_probs, num_frames, vocab_size, BLANK_ID, false,
                           &g_last_token, g_vocab,
                           &g_transcript, &g_transcript_len, &g_transcript_cap,
                           &g_last_conf);
    return g_transcript ? g_transcript : "";
}

WASM_EXPORT(qasr_wasm_ctc_transcript)
const char* qasr_wasm_ctc_transcript(void) {
    return g_transcript ? g_transcript : "";
}

WASM_EXPORT(qasr_wasm_ctc_last_conf)
float qasr_wasm_ctc_last_conf(void) {
    return g_last_conf;
}

WASM_EXPORT(qasr_wasm_tracker_load)
int qasr_wasm_tracker_load(const uint8_t* data, size_t size) {
    quran_tracker_free(g_tracker);
    g_tracker = quran_tracker_load_memory(data, size);
    return g_tracker ? 1 : 0;
}

WASM_EXPORT(qasr_wasm_tracker_reset)
void qasr_wasm_tracker_reset(void) {
    quran_tracker_reset(g_tracker);
}

WASM_EXPORT(qasr_wasm_tracker_update_json)
const char* qasr_wasm_tracker_update_json(const char* transcript_utf8) {
    if (!g_tracker) return "{\"error\":\"tracker not loaded\"}";
    QuranTrackResult r;
    quran_tracker_update(g_tracker, transcript_utf8 ? transcript_utf8 : "", &r);

    const char* st = "SEARCHING";
    if (r.state == QURAN_TRACK_LOCKED) st = "LOCKED";
    else if (r.state == QURAN_TRACK_AMBIGUOUS) st = "AMBIGUOUS";

    size_t cap = sizeof(g_json_buf);
    int n = snprintf(g_json_buf, cap,
        "{\"state\":\"%s\",\"surah\":%d,\"ayah\":%d,\"word_index\":%d,\"word_count\":%d,"
        "\"score\":%.4f,\"margin\":%.4f,\"matched_chars\":%d,"
        "\"alt_surah\":%d,\"alt_ayah\":%d,\"surah_name\":",
        st, r.surah, r.ayah, r.word_index, r.word_count,
        r.score, r.margin, r.matched_chars, r.alt_surah, r.alt_ayah);
    size_t pos = (n > 0 && (size_t)n < cap) ? (size_t)n : cap - 1;
    pos = json_esc(g_json_buf, pos, cap, r.surah_name);

    const char* k2 = ",\"ayah_text\":";
    size_t k2l = strlen(k2);
    if (pos + k2l < cap) { memcpy(g_json_buf + pos, k2, k2l); }
    pos += k2l;
    pos = json_esc(g_json_buf, pos, cap, r.ayah_text);
    if (pos + 2 <= cap) {
        g_json_buf[pos++] = '}';
        g_json_buf[pos++] = '\0';
    } else {
        g_json_buf[cap - 1] = '\0';
    }
    return g_json_buf;
}

WASM_EXPORT(qasr_wasm_tutor_eval_json)
const char* qasr_wasm_tutor_eval_json(int surah, int ayah_start, int ayah_end,
                                      const char* transcript_utf8,
                                      int silent_steps, int is_final) {
    if (!g_tracker) return "{\"error\":\"tracker not loaded\"}";
    QuranTutorReport rep;
    if (!quran_tutor_evaluate(g_tracker, surah, ayah_start, ayah_end,
                              transcript_utf8 ? transcript_utf8 : "",
                              silent_steps, is_final != 0, &rep)) {
        return "{\"error\":\"tutor evaluation failed\"}";
    }
    quran_tutor_report_to_json(&rep, g_json_buf, sizeof(g_json_buf));
    return g_json_buf;
}

WASM_EXPORT(qasr_wasm_surah_info_json)
const char* qasr_wasm_surah_info_json(void) {
    if (!g_tracker) return "[]";
    size_t cap = sizeof(g_json_buf);
    size_t pos = 0;
    g_json_buf[pos++] = '[';
    for (int s = 1; s <= 114; s++) {
        int ac = quran_tracker_surah_ayah_count(g_tracker, s);
        const char* nm = quran_tracker_surah_name(g_tracker, s);
        int n = snprintf(g_json_buf + pos, cap - pos, "%s{\"surah\":%d,\"ayahs\":%d,\"name\":",
                         s > 1 ? "," : "", s, ac);
        if (n > 0) pos += (size_t)n;
        pos = json_esc(g_json_buf, pos, cap, nm);
        if (pos < cap) g_json_buf[pos++] = '}';
    }
    if (pos + 1 < cap) {
        g_json_buf[pos++] = ']';
        g_json_buf[pos] = '\0';
    } else {
        g_json_buf[cap - 1] = '\0';
    }
    return g_json_buf;
}
