/*
 * Quran Shazam Verse Tracker Implementation
 *
 * Pure C99 (+ optional POSIX monotonic clock on non-WASM builds).
 * Two-stage streaming alignment:
 *   1. 3-gram inverted-index diagonal voting with O(1) stamp reset
 *   2. Semi-global alignment over top candidate regions + sticky continuation
 */

#ifndef __wasm__
#define _POSIX_C_SOURCE 200809L
#endif

#include "quran_tracker.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef __wasm__
#include <time.h>
#endif

#define QIDX_MAGIC "QIDX"
#define QIDX_VERSION 1U
#define QIDX_HEADER_SIZE 64U
#define QIDX_SURAH_STRIDE 84U
#define QIDX_AYAH_STRIDE 24U
#define QIDX_WORD_STRIDE 12U

#define NUM_SYMS 28U
#define NUM_BUCKETS (28U * 28U * 28U) /* 21952 */

#define DIAG_SHIFT 4
#define QUERY_WIN_MAX 48
#define QUERY_MIN_CHARS 6
#define TOP_CANDIDATES 48
#define MAX_TOUCHED_BUCKETS 16384

/* Alignment scores */
#define SCORE_EXACT 2
#define SCORE_SOFT 1
#define SCORE_MISMATCH -2
#define SCORE_GAP -2
#define SCORE_SENTINEL -1000
#define STICKY_BONUS 2

/* Soft equivalence: ta (2) <-> ha (25) for ta-marbutah wasl/waqf */
#define SYM_TA 2
#define SYM_HA 25

static inline uint16_t read_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t read_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static double now_ms(void) {
#ifndef __wasm__
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
    return 0.0;
#endif
}

typedef struct {
    uint16_t first_ayah_idx;
    uint16_t ayah_count;
    char name_en[32];
    char name_ar[48];
} SurahMeta;

typedef struct {
    uint32_t skel_offset;
    uint32_t word_offset;
    uint32_t utf8_offset;
    uint16_t surah;
    uint16_t ayah;
    uint16_t skel_len;
    uint16_t word_count;
    uint16_t utf8_len;
} AyahMeta;

typedef struct {
    uint32_t skel_offset;
    uint16_t skel_len;
    uint16_t utf8_rel_offset;
    uint16_t utf8_len;
} WordMeta;

struct QuranTracker {
    uint8_t* blob;
    size_t blob_size;

    uint32_t num_surahs;
    uint32_t num_ayahs;
    uint32_t num_words;
    uint32_t skel_len;
    uint32_t num_postings;
    uint32_t utf8_len;

    SurahMeta* surahs;
    AyahMeta* ayahs;
    WordMeta* words;
    const uint8_t* skel;
    const uint8_t* gram_off_raw;
    const uint8_t* postings_raw;
    const char* utf8_text;

    /* O(1)-reset voting table */
    uint32_t diag_buckets;
    uint16_t* vote_counts;
    uint32_t* vote_stamp;
    uint32_t cur_stamp;
    uint32_t touched[MAX_TOUCHED_BUCKETS];

    /* Sticky state across updates */
    bool has_lock;
    int32_t prev_end_pos;
    int prev_surah;
    int prev_ayah;

    /* Scratch buffers for query normalization & DP */
    uint8_t* norm_buf;
    size_t norm_cap;
};

/* Lookup table for Arabic block U+0600..U+06FF -> 0 (strip) or 1..27. */
static uint8_t g_u06_map[256];
static bool g_u06_init = false;

static void init_u06_map(void) {
    if (g_u06_init) return;
    memset(g_u06_map, 0, sizeof(g_u06_map));
    g_u06_map[0x28] = 1;  /* ب */
    g_u06_map[0x2A] = 2;  /* ت */
    g_u06_map[0x2B] = 3;  /* ث */
    g_u06_map[0x2C] = 4;  /* ج */
    g_u06_map[0x2D] = 5;  /* ح */
    g_u06_map[0x2E] = 6;  /* خ */
    g_u06_map[0x2F] = 7;  /* د */
    g_u06_map[0x30] = 8;  /* ذ */
    g_u06_map[0x31] = 9;  /* ر */
    g_u06_map[0x32] = 10; /* ز */
    g_u06_map[0x33] = 11; /* س */
    g_u06_map[0x34] = 12; /* ش */
    g_u06_map[0x35] = 13; /* ص */
    g_u06_map[0x36] = 14; /* ض */
    g_u06_map[0x37] = 15; /* ط */
    g_u06_map[0x38] = 16; /* ظ */
    g_u06_map[0x39] = 17; /* ع */
    g_u06_map[0x3A] = 18; /* غ */
    g_u06_map[0x41] = 19; /* ف */
    g_u06_map[0x42] = 20; /* ق */
    g_u06_map[0x43] = 21; /* ك */
    g_u06_map[0x44] = 22; /* ل */
    g_u06_map[0x45] = 23; /* م */
    g_u06_map[0x46] = 24; /* ن */
    g_u06_map[0x47] = 25; /* ه */
    g_u06_map[0x48] = 26; /* و */
    g_u06_map[0x4A] = 27; /* ي */
    g_u06_map[0x29] = 25; /* ة -> ه */
    g_u06_map[0xBA] = 24; /* ں -> ن */
    g_u06_map[0xFE] = 23; /* ۾ -> م */
    g_u06_init = true;
}

size_t quran_tracker_normalize_utf8(const char* utf8, uint8_t* out, size_t out_cap) {
    if (!utf8 || !out || out_cap == 0) return 0;
    if (!g_u06_init) init_u06_map();

    size_t n = 0;
    uint8_t prev = 0;
    const uint8_t* p = (const uint8_t*)utf8;

    while (*p) {
        uint32_t cp = 0;
        uint8_t b0 = p[0];
        if (b0 < 0x80U) {
            cp = b0;
            p += 1;
        } else if ((b0 & 0xE0U) == 0xC0U && (p[1] & 0xC0U) == 0x80U) {
            cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
            p += 2;
        } else if ((b0 & 0xF0U) == 0xE0U && (p[1] & 0xC0U) == 0x80U &&
                   (p[2] & 0xC0U) == 0x80U) {
            cp = ((uint32_t)(b0 & 0x0FU) << 12) |
                 ((uint32_t)(p[1] & 0x3FU) << 6) |
                 (uint32_t)(p[2] & 0x3FU);
            p += 3;
        } else if ((b0 & 0xF8U) == 0xF0U && (p[1] & 0xC0U) == 0x80U &&
                   (p[2] & 0xC0U) == 0x80U && (p[3] & 0xC0U) == 0x80U) {
            cp = ((uint32_t)(b0 & 0x07U) << 18) |
                 ((uint32_t)(p[1] & 0x3FU) << 12) |
                 ((uint32_t)(p[2] & 0x3FU) << 6) |
                 (uint32_t)(p[3] & 0x3FU);
            p += 4;
        } else {
            p += 1;
            continue;
        }

        if (cp >= 0x0600U && cp <= 0x06FFU) {
            uint8_t sym = g_u06_map[cp - 0x0600U];
            if (sym != 0 && sym != prev) {
                if (n < out_cap) {
                    out[n++] = sym;
                    prev = sym;
                } else {
                    break;
                }
            }
        }
    }
    return n;
}

QuranTracker* quran_tracker_load_memory(const uint8_t* data, size_t size) {
    if (!data || size < QIDX_HEADER_SIZE) return NULL;
    if (memcmp(data, QIDX_MAGIC, 4) != 0) return NULL;
    if (read_u32(data + 4) != QIDX_VERSION) return NULL;

    uint32_t num_surahs = read_u32(data + 8);
    uint32_t num_ayahs = read_u32(data + 12);
    uint32_t num_words = read_u32(data + 16);
    uint32_t skel_len = read_u32(data + 20);
    uint32_t num_postings = read_u32(data + 24);
    uint32_t utf8_len = read_u32(data + 28);

    uint32_t surah_off = read_u32(data + 32);
    uint32_t ayah_off = read_u32(data + 36);
    uint32_t word_off = read_u32(data + 40);
    uint32_t skel_off = read_u32(data + 44);
    uint32_t gram_off = read_u32(data + 48);
    uint32_t post_off = read_u32(data + 52);
    uint32_t utf8_off = read_u32(data + 56);

    if (num_surahs == 0 || num_ayahs == 0 || skel_len < 3) return NULL;
    if ((size_t)surah_off + (size_t)num_surahs * QIDX_SURAH_STRIDE > size) return NULL;
    if ((size_t)ayah_off + (size_t)num_ayahs * QIDX_AYAH_STRIDE > size) return NULL;
    if ((size_t)word_off + (size_t)num_words * QIDX_WORD_STRIDE > size) return NULL;
    if ((size_t)skel_off + (size_t)skel_len > size) return NULL;
    if ((size_t)gram_off + (size_t)(NUM_BUCKETS + 1U) * 4U > size) return NULL;
    if ((size_t)post_off + (size_t)num_postings * 4U > size) return NULL;
    if ((size_t)utf8_off + (size_t)utf8_len > size) return NULL;

    QuranTracker* tr = (QuranTracker*)calloc(1, sizeof(QuranTracker));
    if (!tr) return NULL;

    tr->blob = (uint8_t*)malloc(size);
    if (!tr->blob) {
        free(tr);
        return NULL;
    }
    memcpy(tr->blob, data, size);
    tr->blob_size = size;

    tr->num_surahs = num_surahs;
    tr->num_ayahs = num_ayahs;
    tr->num_words = num_words;
    tr->skel_len = skel_len;
    tr->num_postings = num_postings;
    tr->utf8_len = utf8_len;

    tr->surahs = (SurahMeta*)calloc(num_surahs, sizeof(SurahMeta));
    tr->ayahs = (AyahMeta*)calloc(num_ayahs, sizeof(AyahMeta));
    tr->words = (WordMeta*)calloc(num_words ? num_words : 1, sizeof(WordMeta));
    tr->diag_buckets = (skel_len >> DIAG_SHIFT) + 16U;
    tr->vote_counts = (uint16_t*)calloc(tr->diag_buckets, sizeof(uint16_t));
    tr->vote_stamp = (uint32_t*)calloc(tr->diag_buckets, sizeof(uint32_t));
    tr->norm_cap = 2048;
    tr->norm_buf = (uint8_t*)malloc(tr->norm_cap);

    if (!tr->surahs || !tr->ayahs || !tr->words || !tr->vote_counts ||
        !tr->vote_stamp || !tr->norm_buf) {
        quran_tracker_free(tr);
        return NULL;
    }

    const uint8_t* sp = tr->blob + surah_off;
    for (uint32_t i = 0; i < num_surahs; i++, sp += QIDX_SURAH_STRIDE) {
        tr->surahs[i].first_ayah_idx = read_u16(sp);
        tr->surahs[i].ayah_count = read_u16(sp + 2);
        memcpy(tr->surahs[i].name_en, sp + 4, 32);
        tr->surahs[i].name_en[31] = '\0';
        memcpy(tr->surahs[i].name_ar, sp + 36, 48);
        tr->surahs[i].name_ar[47] = '\0';
    }

    const uint8_t* ap = tr->blob + ayah_off;
    for (uint32_t i = 0; i < num_ayahs; i++, ap += QIDX_AYAH_STRIDE) {
        tr->ayahs[i].skel_offset = read_u32(ap);
        tr->ayahs[i].word_offset = read_u32(ap + 4);
        tr->ayahs[i].utf8_offset = read_u32(ap + 8);
        tr->ayahs[i].surah = read_u16(ap + 12);
        tr->ayahs[i].ayah = read_u16(ap + 14);
        tr->ayahs[i].skel_len = read_u16(ap + 16);
        tr->ayahs[i].word_count = read_u16(ap + 18);
        tr->ayahs[i].utf8_len = read_u16(ap + 20);
    }

    const uint8_t* wp = tr->blob + word_off;
    for (uint32_t i = 0; i < num_words; i++, wp += QIDX_WORD_STRIDE) {
        tr->words[i].skel_offset = read_u32(wp);
        tr->words[i].skel_len = read_u16(wp + 4);
        tr->words[i].utf8_rel_offset = read_u16(wp + 6);
        tr->words[i].utf8_len = read_u16(wp + 8);
    }

    tr->skel = tr->blob + skel_off;
    tr->gram_off_raw = tr->blob + gram_off;
    tr->postings_raw = tr->blob + post_off;
    tr->utf8_text = (const char*)(tr->blob + utf8_off);
    tr->cur_stamp = 1;
    init_u06_map();

    return tr;
}

QuranTracker* quran_tracker_load(const char* index_path) {
    if (!index_path || !*index_path) return NULL;
    FILE* f = fopen(index_path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);

    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }

    QuranTracker* tr = quran_tracker_load_memory(buf, (size_t)sz);
    free(buf);
    return tr;
}

void quran_tracker_free(QuranTracker* tr) {
    if (!tr) return;
    free(tr->blob);
    free(tr->surahs);
    free(tr->ayahs);
    free(tr->words);
    free(tr->vote_counts);
    free(tr->vote_stamp);
    free(tr->norm_buf);
    free(tr);
}

void quran_tracker_reset(QuranTracker* tr) {
    if (!tr) return;
    tr->has_lock = false;
    tr->prev_end_pos = 0;
    tr->prev_surah = 0;
    tr->prev_ayah = 0;
}

/* Binary search ayah containing skel position `pos`. */
static int find_ayah_at_pos(const QuranTracker* tr, uint32_t pos) {
    int lo = 0;
    int hi = (int)tr->num_ayahs - 1;
    int best = 0;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        uint32_t start = tr->ayahs[mid].skel_offset;
        if (start <= pos) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    /* If pos fell on a surah sentinel 0, clamp backward into the last ayah */
    return best;
}

static int find_word_in_ayah(const QuranTracker* tr, int ayah_idx, uint32_t pos) {
    const AyahMeta* am = &tr->ayahs[ayah_idx];
    if (am->word_count == 0) return 0;
    for (uint16_t w = 0; w < am->word_count; w++) {
        const WordMeta* wm = &tr->words[am->word_offset + w];
        if (pos < wm->skel_offset + wm->skel_len) {
            return (int)w + 1;
        }
    }
    return (int)am->word_count;
}

static int find_ayah_idx(const QuranTracker* tr, int surah, int ayah) {
    if (!tr || surah < 1 || (uint32_t)surah > tr->num_surahs) return -1;
    const SurahMeta* sm = &tr->surahs[surah - 1];
    if (ayah < 1 || ayah > (int)sm->ayah_count) return -1;
    return (int)sm->first_ayah_idx + (ayah - 1);
}

int quran_tracker_num_ayahs(const QuranTracker* tr) {
    return tr ? (int)tr->num_ayahs : 0;
}

const uint8_t* quran_tracker_ayah_skel(const QuranTracker* tr, int surah, int ayah,
                                       size_t* out_len) {
    int idx = find_ayah_idx(tr, surah, ayah);
    if (idx < 0) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    if (out_len) *out_len = tr->ayahs[idx].skel_len;
    return tr->skel + tr->ayahs[idx].skel_offset;
}

const char* quran_tracker_ayah_text(const QuranTracker* tr, int surah, int ayah) {
    int idx = find_ayah_idx(tr, surah, ayah);
    if (idx < 0) return "";
    return tr->utf8_text + tr->ayahs[idx].utf8_offset;
}

const char* quran_tracker_surah_name(const QuranTracker* tr, int surah) {
    if (!tr || surah < 1 || (uint32_t)surah > tr->num_surahs) return "";
    return tr->surahs[surah - 1].name_en;
}

int quran_tracker_surah_ayah_count(const QuranTracker* tr, int surah) {
    if (!tr || surah < 1 || (uint32_t)surah > tr->num_surahs) return 0;
    return (int)tr->surahs[surah - 1].ayah_count;
}

int quran_tracker_ayah_word_count(const QuranTracker* tr, int surah, int ayah) {
    int idx = find_ayah_idx(tr, surah, ayah);
    if (idx < 0) return 0;
    return (int)tr->ayahs[idx].word_count;
}

bool quran_tracker_get_word(const QuranTracker* tr, int surah, int ayah,
                            int word_idx_0based, char* out_utf8, size_t out_cap) {
    if (!out_utf8 || out_cap == 0) return false;
    out_utf8[0] = '\0';
    int idx = find_ayah_idx(tr, surah, ayah);
    if (idx < 0 || word_idx_0based < 0) return false;
    const AyahMeta* am = &tr->ayahs[idx];
    if (word_idx_0based >= (int)am->word_count) return false;
    const WordMeta* wm = &tr->words[am->word_offset + (uint32_t)word_idx_0based];
    size_t copy_len = wm->utf8_len;
    if (copy_len >= out_cap) copy_len = out_cap - 1;
    memcpy(out_utf8, tr->utf8_text + am->utf8_offset + wm->utf8_rel_offset, copy_len);
    out_utf8[copy_len] = '\0';
    return true;
}

/* Semi-global alignment: free start/end in `ref`, full `query[0..qlen-1]` aligned.
 * Writes best score and ending position in `ref` (1-based length consumed). */
static int align_semi_global(const uint8_t* query, int qlen,
                             const uint8_t* ref, int rlen,
                             int* out_end_j) {
    int dp0[QUERY_WIN_MAX + 192];
    int dp1[QUERY_WIN_MAX + 192];
    if (rlen >= QUERY_WIN_MAX + 192) rlen = QUERY_WIN_MAX + 191;

    for (int j = 0; j <= rlen; j++) dp0[j] = 0;

    int* prev = dp0;
    int* curr = dp1;

    for (int i = 1; i <= qlen; i++) {
        uint8_t qc = query[i - 1];
        curr[0] = prev[0] + SCORE_GAP;
        for (int j = 1; j <= rlen; j++) {
            uint8_t rc = ref[j - 1];
            int sub;
            if (rc == 0) {
                sub = SCORE_SENTINEL;
            } else if (qc == rc) {
                sub = SCORE_EXACT;
            } else if ((qc == SYM_TA && rc == SYM_HA) || (qc == SYM_HA && rc == SYM_TA)) {
                sub = SCORE_SOFT;
            } else {
                sub = SCORE_MISMATCH;
            }

            int d = prev[j - 1] + sub;
            int ins = prev[j] + SCORE_GAP;
            int del = curr[j - 1] + (rc == 0 ? SCORE_SENTINEL : SCORE_GAP);
            int best = d;
            if (ins > best) best = ins;
            if (del > best) best = del;
            curr[j] = best;
        }
        int* tmp = prev;
        prev = curr;
        curr = tmp;
    }

    int best_score = -1000000;
    int best_j = 0;
    for (int j = 1; j <= rlen; j++) {
        if (prev[j] > best_score) {
            best_score = prev[j];
            best_j = j;
        }
    }
    *out_end_j = best_j;
    return best_score;
}

typedef struct {
    int32_t diag_pos;
    int32_t ref_start;
    int32_t ref_end;
    uint16_t votes;
} CandRegion;

bool quran_tracker_update(QuranTracker* tr, const char* transcript_utf8,
                          QuranTrackResult* out) {
    if (!tr || !out) return false;
    memset(out, 0, sizeof(*out));
    out->state = QURAN_TRACK_SEARCHING;
    out->surah_name = "";
    out->ayah_text = "";

    double t0 = now_ms();
    if (!transcript_utf8 || !*transcript_utf8) {
        out->query_ms = now_ms() - t0;
        return true;
    }

    size_t slen = strlen(transcript_utf8);
    if (slen + 4 > tr->norm_cap) {
        size_t new_cap = tr->norm_cap * 2;
        while (slen + 4 > new_cap) new_cap *= 2;
        uint8_t* grown = (uint8_t*)realloc(tr->norm_buf, new_cap);
        if (!grown) return false;
        tr->norm_buf = grown;
        tr->norm_cap = new_cap;
    }

    size_t total_norm = quran_tracker_normalize_utf8(transcript_utf8, tr->norm_buf, tr->norm_cap);
    int qlen = (total_norm > QUERY_WIN_MAX) ? QUERY_WIN_MAX : (int)total_norm;
    out->matched_chars = qlen;

    if (qlen < QUERY_MIN_CHARS) {
        out->query_ms = now_ms() - t0;
        return true;
    }

    const uint8_t* query = tr->norm_buf + (total_norm - (size_t)qlen);

    /* Stage 1: 3-gram diagonal voting */
    tr->cur_stamp++;
    if (tr->cur_stamp == 0) {
        memset(tr->vote_stamp, 0, tr->diag_buckets * sizeof(uint32_t));
        tr->cur_stamp = 1;
    }
    uint32_t stamp = tr->cur_stamp;
    uint32_t touched_n = 0;

    for (int i = 0; i <= qlen - 3; i++) {
        uint32_t g = ((uint32_t)query[i] * NUM_SYMS + (uint32_t)query[i + 1]) * NUM_SYMS +
                     (uint32_t)query[i + 2];
        uint32_t p0 = read_u32(tr->gram_off_raw + g * 4U);
        uint32_t p1 = read_u32(tr->gram_off_raw + (g + 1U) * 4U);
        uint32_t cnt = p1 - p0;
        if (cnt == 0) continue;

        /* Skip ultra-frequent 3-grams only if > 8000 occurrences (still preserves speed) */
        if (cnt > 8000U) continue;

        for (uint32_t p = p0; p < p1; p++) {
            uint32_t pos = read_u32(tr->postings_raw + p * 4U);
            uint32_t diag = (pos >= (uint32_t)i) ? (pos - (uint32_t)i) : 0U;
            uint32_t b = diag >> DIAG_SHIFT;
            if (b >= tr->diag_buckets) continue;

            if (tr->vote_stamp[b] != stamp) {
                tr->vote_stamp[b] = stamp;
                tr->vote_counts[b] = 1;
                if (touched_n < MAX_TOUCHED_BUCKETS) {
                    tr->touched[touched_n++] = b;
                }
            } else if (tr->vote_counts[b] < 65535U) {
                tr->vote_counts[b]++;
            }
        }
    }

    /* Collect top K distinct diagonal regions */
    CandRegion cands[TOP_CANDIDATES + 1];
    int n_cands = 0;

    /* Inject sticky continuation region first if previously locked */
    if (tr->has_lock) {
        int32_t d0 = tr->prev_end_pos - qlen;
        int32_t rs = d0 - 24;
        int32_t re = tr->prev_end_pos + 72;
        if (rs < 0) rs = 0;
        if (re > (int32_t)tr->skel_len) re = (int32_t)tr->skel_len;
        cands[n_cands++] = (CandRegion){d0, rs, re, 9999};
    }

    for (uint32_t ti = 0; ti < touched_n; ti++) {
        uint32_t b = tr->touched[ti];
        uint16_t v = tr->vote_counts[b];
        if (v < 2 && qlen >= 24) continue;

        int32_t diag_pos = (int32_t)(b << DIAG_SHIFT);
        int32_t rs = diag_pos - 16;
        int32_t re = diag_pos + qlen + 24;
        if (rs < 0) rs = 0;
        if (re > (int32_t)tr->skel_len) re = (int32_t)tr->skel_len;

        /* De-duplicate only diagonals within 16 chars (preserve nearby mutashabihat) */
        bool merged = false;
        for (int c = 0; c < n_cands; c++) {
            int32_t diff = diag_pos - cands[c].diag_pos;
            if (diff < 0) diff = -diff;
            if (diff <= 16) {
                if (v > cands[c].votes && cands[c].votes != 9999) {
                    cands[c].diag_pos = diag_pos;
                    cands[c].ref_start = rs;
                    cands[c].ref_end = re;
                    cands[c].votes = v;
                }
                merged = true;
                break;
            }
        }
        if (merged) continue;

        if (n_cands < TOP_CANDIDATES) {
            cands[n_cands++] = (CandRegion){diag_pos, rs, re, v};
        } else {
            int min_idx = 0;
            for (int c = 1; c < n_cands; c++) {
                if (cands[c].votes < cands[min_idx].votes) min_idx = c;
            }
            if (v > cands[min_idx].votes) {
                cands[min_idx] = (CandRegion){diag_pos, rs, re, v};
            }
        }
    }

    if (n_cands == 0) {
        out->query_ms = now_ms() - t0;
        return true;
    }

    /* Stage 2: Semi-global alignment over candidate regions */
    int best_score = -1000000;
    int32_t best_end_pos = 0;
    int best_ayah_idx = -1;

    int second_score = -1000000;
    int second_ayah_idx = -1;

    for (int c = 0; c < n_cands; c++) {
        int32_t rs = cands[c].ref_start;
        int32_t re = cands[c].ref_end;
        int rlen = (int)(re - rs);
        if (rlen < 4) continue;

        int end_j = 0;
        int raw_score = align_semi_global(query, qlen, tr->skel + rs, rlen, &end_j);
        if (end_j <= 0) continue;

        int32_t abs_end = rs + end_j - 1;
        if (abs_end < 0) abs_end = 0;
        if ((uint32_t)abs_end >= tr->skel_len) abs_end = (int32_t)tr->skel_len - 1;

        /* Skip sentinel-only endpoints */
        if (tr->skel[abs_end] == 0 && abs_end > 0) abs_end--;

        int aidx = find_ayah_at_pos(tr, (uint32_t)abs_end);

        int eff_score = raw_score;
        if (tr->has_lock &&
            abs_end >= tr->prev_end_pos - 8 &&
            abs_end <= tr->prev_end_pos + 96) {
            eff_score += STICKY_BONUS;
        }

        if (eff_score > best_score) {
            /* Demote old best to second if it's a distinct ayah (>1 ayah away) */
            if (best_ayah_idx >= 0 && abs(best_ayah_idx - aidx) > 1) {
                if (best_score > second_score) {
                    second_score = best_score;
                    second_ayah_idx = best_ayah_idx;
                }
            }
            best_score = eff_score;
            best_end_pos = abs_end;
            best_ayah_idx = aidx;
        } else if (best_ayah_idx >= 0 && abs(best_ayah_idx - aidx) > 1) {
            if (eff_score > second_score) {
                second_score = eff_score;
                second_ayah_idx = aidx;
            }
        }
    }

    if (best_ayah_idx < 0) {
        out->query_ms = now_ms() - t0;
        return true;
    }

    float max_possible = 2.0f * (float)qlen;
    float norm_score = (float)best_score / max_possible;
    if (norm_score < 0.0f) norm_score = 0.0f;
    if (norm_score > 1.0f) norm_score = 1.0f;

    float margin = (second_ayah_idx >= 0)
        ? ((float)(best_score - second_score) / max_possible)
        : norm_score;
    if (margin < 0.0f) margin = 0.0f;

    const AyahMeta* am = &tr->ayahs[best_ayah_idx];
    out->score = norm_score;
    out->margin = margin;

    if (second_ayah_idx >= 0) {
        out->alt_surah = tr->ayahs[second_ayah_idx].surah;
        out->alt_ayah = tr->ayahs[second_ayah_idx].ayah;
    }

    bool same_surah_sticky = tr->has_lock && (am->surah == tr->prev_surah) &&
                             (best_end_pos >= tr->prev_end_pos - 8);

    bool short_exact = (qlen >= 7 && norm_score >= 0.90f && margin >= 0.25f);
    float min_score = (qlen >= 16) ? 0.52f : 0.58f;
    if (short_exact || (qlen >= 10 && norm_score >= min_score)) {
        out->surah = am->surah;
        out->ayah = am->ayah;
        out->word_count = am->word_count;
        out->word_index = find_word_in_ayah(tr, best_ayah_idx, (uint32_t)best_end_pos);
        out->surah_name = tr->surahs[am->surah - 1].name_en;
        out->ayah_text = tr->utf8_text + am->utf8_offset;

        if (margin >= 0.06f || same_surah_sticky) {
            out->state = QURAN_TRACK_LOCKED;
            tr->has_lock = true;
            tr->prev_end_pos = best_end_pos;
            tr->prev_surah = am->surah;
            tr->prev_ayah = am->ayah;
        } else {
            out->state = QURAN_TRACK_AMBIGUOUS;
        }
    }

    out->query_ms = now_ms() - t0;
    return true;
}
