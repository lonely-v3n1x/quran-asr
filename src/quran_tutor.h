/*
 * Quran Reciter Tutor & Sub-Phonemic Tajwid Analyzer
 *
 * Pure C99, WASM-ready deterministic tutor built on top of QuranTracker's
 * 6,236-ayah Uthmani index and Zipformer2's 251-token grapheme+harakat output.
 */

#ifndef QURAN_TUTOR_H
#define QURAN_TUTOR_H

#include "quran_tracker.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QTUTOR_MAX_WORDS 256

typedef enum QuranWordStatus {
    QWORD_PENDING = 0,
    QWORD_CORRECT,
    QWORD_HARAKAH,
    QWORD_WRONG,
    QWORD_SKIPPED
} QuranWordStatus;

typedef enum QuranTajwidFlags {
    TAJWID_NONE      = 0,
    TAJWID_MADD_LONG = 1 << 0,
    TAJWID_GHUNNAH   = 1 << 1,
    TAJWID_QALQALAH  = 1 << 2
} QuranTajwidFlags;

typedef struct QuranWordFeedback {
    int surah;
    int ayah;
    int word_index;          /* 1-based within ayah */
    QuranWordStatus status;
    uint8_t expected_vowel;  /* 0=none, 1=fatha, 2=damma, 3=kasra */
    uint8_t heard_vowel;
    uint8_t tajwid_flags;
    float match_ratio;       /* 0.0..1.0 consonant match ratio */
    char utf8_word[64];
} QuranWordFeedback;

typedef struct QuranTajwidSummary {
    int expected_madd_long;
    int heard_madd_long;
    int max_madd_counts;     /* longest prolongation run observed (0..6+) */
    int expected_ghunnah;
    int heard_ghunnah;
    int expected_qalqalah;
    int heard_qalqalah;
    bool madd_short_warning;
} QuranTajwidSummary;

typedef struct QuranTutorReport {
    int surah;
    int ayah_start;
    int ayah_end;
    int num_words;
    QuranWordFeedback words[QTUTOR_MAX_WORDS];
    int words_correct;
    int words_harakah;
    int words_wrong;
    int words_skipped;
    int words_pending;
    float word_accuracy;     /* (correct) / (evaluated non-pending words) */
    QuranTajwidSummary tajwid;
    bool hesitating;
    char hint_text[160];     /* next 1-2 Uthmani words when hesitating */
    bool mutashabihat_warning;
    int mutashabihat_surah;
    int mutashabihat_ayah;
} QuranTutorReport;

/* Evaluate cumulative ASR transcript against canonical passage
 * (surah, ayah_start..ayah_end).
 * silent_steps: consecutive steps without new transcript output (for hesitation hints).
 * is_final: true at end-of-stream. */
bool quran_tutor_evaluate(const QuranTracker* tr,
                          int surah, int ayah_start, int ayah_end,
                          const char* transcript_utf8,
                          int silent_steps, bool is_final,
                          QuranTutorReport* out);

/* Serialize a QuranTutorReport into JSON for CLI or WASM JS consumers. */
size_t quran_tutor_report_to_json(const QuranTutorReport* r, char* out, size_t cap);

/* Human-readable helpers */
const char* quran_word_status_name(QuranWordStatus st);
const char* quran_vowel_name(uint8_t vowel);

#ifdef __cplusplus
}
#endif

#endif /* QURAN_TUTOR_H */
