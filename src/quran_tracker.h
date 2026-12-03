/*
 * Quran Shazam Verse Tracker
 *
 * Pure C99, WASM-ready real-time verse and word tracker over all 6,236 ayat.
 * Uses a 27-symbol phonetic skeleton, 3-gram diagonal voting, and semi-global
 * banded alignment with sticky forward continuation.
 */

#ifndef QURAN_TRACKER_H
#define QURAN_TRACKER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum QuranTrackState {
    QURAN_TRACK_SEARCHING = 0,
    QURAN_TRACK_AMBIGUOUS,
    QURAN_TRACK_LOCKED
} QuranTrackState;

typedef struct QuranTrackResult {
    QuranTrackState state;
    int surah;              /* 1..114 (0 if searching) */
    int ayah;               /* 1..286 (0 if searching) */
    int word_index;         /* 1-based current word in ayah (0 if searching) */
    int word_count;         /* total words in matched ayah */
    float score;            /* normalized alignment score 0..1 */
    float margin;           /* gap to best distinct-ayah runner-up 0..1 */
    int matched_chars;      /* skeleton query length used */
    int alt_surah;          /* 2nd-best distinct ayah (for mutashabihat) */
    int alt_ayah;
    const char* surah_name; /* English transliterated name ("" if searching) */
    const char* ayah_text;  /* UTF-8 Uthmani text of matched ayah ("" if searching) */
    double query_ms;        /* tracker query latency in ms */
} QuranTrackResult;

typedef struct QuranTracker QuranTracker;

/* Load binary index (`data/quran_index.bin`) from file (native). */
QuranTracker* quran_tracker_load(const char* index_path);

/* Load binary index from a caller-owned or copied memory buffer (WASM-friendly).
 * Copies `data` internally so the caller may free it after this call returns. */
QuranTracker* quran_tracker_load_memory(const uint8_t* data, size_t size);

/* Free tracker resources. */
void quran_tracker_free(QuranTracker* tr);

/* Reset sticky tracking history for a new recitation stream. */
void quran_tracker_reset(QuranTracker* tr);

/* Normalize arbitrary UTF-8 Arabic/ASR text into collapsed 27-symbol
 * phonetic skeleton bytes (1..27). Returns number of bytes written. */
size_t quran_tracker_normalize_utf8(const char* utf8, uint8_t* out, size_t out_cap);

/* Update tracker with the latest cumulative UTF-8 transcript and emit result. */
bool quran_tracker_update(QuranTracker* tr, const char* transcript_utf8,
                          QuranTrackResult* out);

/* Query index metadata / direct lookups (useful for tests & tutoring). */
int quran_tracker_num_ayahs(const QuranTracker* tr);
const uint8_t* quran_tracker_ayah_skel(const QuranTracker* tr, int surah, int ayah,
                                       size_t* out_len);
const char* quran_tracker_ayah_text(const QuranTracker* tr, int surah, int ayah);
const char* quran_tracker_surah_name(const QuranTracker* tr, int surah);
int quran_tracker_surah_ayah_count(const QuranTracker* tr, int surah);
int quran_tracker_ayah_word_count(const QuranTracker* tr, int surah, int ayah);
bool quran_tracker_get_word(const QuranTracker* tr, int surah, int ayah,
                            int word_idx_0based, char* out_utf8, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* QURAN_TRACKER_H */
