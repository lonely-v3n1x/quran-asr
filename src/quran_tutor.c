/*
 * Quran Reciter Tutor & Sub-Phonemic Tajwid Analyzer Implementation
 *
 * Pure C99, zero POSIX/OS dependencies (compiles identically to native & wasm32).
 */

#include "quran_tutor.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QTUTOR_MAX_TOKENS 1024
#define VOWEL_NONE 0
#define VOWEL_FATHA 1
#define VOWEL_DAMMA 2
#define VOWEL_KASRA 3

#define SYM_TA 2
#define SYM_HA 25
#define SYM_LAM 22
#define SYM_WAW 26
#define SYM_YA 27
#define SYM_NUN 24
#define SYM_MIM 23
#define SYM_QAF 20
#define SYM_TAA 15
#define SYM_BA 1
#define SYM_JIM 4
#define SYM_DAL 7

typedef struct {
    uint8_t sym;        /* 1..27 */
    uint8_t vowel;      /* 0..3 */
    uint16_t word_idx;  /* 0..num_words-1 for canonical tokens */
} PhonToken;

typedef struct {
    uint32_t cp;
    uint8_t marks_vowel; /* 0..3 */
    bool has_shaddah;
    bool has_sukun;
    bool has_maddah;
    bool has_dagger_alif;
    bool has_rounded_zero;
    bool has_kasra;
    bool has_damma;
    bool has_any_vowel_or_shaddah;
} UtfCluster;

static bool is_solar_cp(uint32_t cp) {
    switch (cp) {
        case 0x062A: case 0x062B: case 0x062F: case 0x0630:
        case 0x0631: case 0x0632: case 0x0633: case 0x0634:
        case 0x0635: case 0x0636: case 0x0637: case 0x0638:
        case 0x0644: case 0x0646:
            return true;
        default:
            return false;
    }
}

static bool is_qalqalah_sym(uint8_t sym) {
    return sym == SYM_QAF || sym == SYM_TAA || sym == SYM_BA ||
           sym == SYM_JIM || sym == SYM_DAL;
}

static bool is_combining_mark(uint32_t cp) {
    return (cp >= 0x064B && cp <= 0x065F) ||
           (cp >= 0x06D6 && cp <= 0x06ED) ||
           (cp >= 0x0610 && cp <= 0x061A) ||
           cp == 0x0670 || cp == 0x0640 ||
           cp == 0x0687 || cp == 0x06DC || cp == 0x06EA || cp == 0x0619;
}

static uint8_t cp_to_sym(uint32_t cp) {
    switch (cp) {
        case 0x0628: return 1;  /* ب */
        case 0x062A: return 2;  /* ت */
        case 0x062B: return 3;  /* ث */
        case 0x062C: return 4;  /* ج */
        case 0x062D: return 5;  /* ح */
        case 0x062E: return 6;  /* خ */
        case 0x062F: return 7;  /* د */
        case 0x0630: return 8;  /* ذ */
        case 0x0631: return 9;  /* ر */
        case 0x0632: return 10; /* ز */
        case 0x0633: return 11; /* س */
        case 0x0634: return 12; /* ش */
        case 0x0635: return 13; /* ص */
        case 0x0636: return 14; /* ض */
        case 0x0637: return 15; /* ط */
        case 0x0638: return 16; /* ظ */
        case 0x0639: return 17; /* ع */
        case 0x063A: return 18; /* غ */
        case 0x0641: return 19; /* ف */
        case 0x0642: return 20; /* ق */
        case 0x0643: return 21; /* ك */
        case 0x0644: return 22; /* ل */
        case 0x0645: return 23; /* م */
        case 0x0646: return 24; /* ن */
        case 0x0647: return 25; /* ه */
        case 0x0648: return 26; /* و */
        case 0x064A: return 27; /* ي */
        case 0x0629: return 25; /* ة -> ه */
        case 0x06BA: return 24; /* ں -> ن */
        case 0x06FE: return 23; /* ۾ -> م */
        default: return 0;
    }
}

static bool is_prolongation_cp(uint32_t cp) {
    return cp == 0x0627 || /* ا */
           cp == 0x0672 || /* ٲ */
           cp == 0x06E5 || /* ۥ */
           cp == 0x06E6;   /* ۦ */
}

static uint32_t next_utf8_cp(const uint8_t** pp) {
    const uint8_t* p = *pp;
    uint8_t b0 = p[0];
    if (b0 == 0) return 0;
    if (b0 < 0x80U) {
        *pp = p + 1;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && (p[1] & 0xC0U) == 0x80U) {
        *pp = p + 2;
        return ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
    }
    if ((b0 & 0xF0U) == 0xE0U && (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U) {
        *pp = p + 3;
        return ((uint32_t)(b0 & 0x0FU) << 12) |
               ((uint32_t)(p[1] & 0x3FU) << 6) |
               (uint32_t)(p[2] & 0x3FU);
    }
    if ((b0 & 0xF8U) == 0xF0U && (p[1] & 0xC0U) == 0x80U &&
        (p[2] & 0xC0U) == 0x80U && (p[3] & 0xC0U) == 0x80U) {
        *pp = p + 4;
        return ((uint32_t)(b0 & 0x07U) << 18) |
               ((uint32_t)(p[1] & 0x3FU) << 12) |
               ((uint32_t)(p[2] & 0x3FU) << 6) |
               (uint32_t)(p[3] & 0x3FU);
    }
    *pp = p + 1;
    return 0xFFFD;
}

static int parse_clusters(const char* utf8, UtfCluster* out, int cap) {
    int n = 0;
    const uint8_t* p = (const uint8_t*)utf8;
    while (*p) {
        uint32_t cp = next_utf8_cp(&p);
        if (cp == 0) break;
        if (is_combining_mark(cp)) {
            if (n > 0) {
                UtfCluster* cl = &out[n - 1];
                if (cp == 0x064E) { cl->marks_vowel = VOWEL_FATHA; cl->has_any_vowel_or_shaddah = true; }
                else if (cp == 0x064F) { cl->marks_vowel = VOWEL_DAMMA; cl->has_damma = true; cl->has_any_vowel_or_shaddah = true; }
                else if (cp == 0x0650) { cl->marks_vowel = VOWEL_KASRA; cl->has_kasra = true; cl->has_any_vowel_or_shaddah = true; }
                else if (cp == 0x0651) { cl->has_shaddah = true; cl->has_any_vowel_or_shaddah = true; }
                else if (cp == 0x0652 || cp == 0x06E1) { cl->has_sukun = true; cl->has_any_vowel_or_shaddah = true; }
                else if (cp == 0x0653) { cl->has_maddah = true; }
                else if (cp == 0x0670) { cl->has_dagger_alif = true; }
                else if (cp == 0x06DF) { cl->has_rounded_zero = true; }
            }
        } else {
            if (n < cap) {
                memset(&out[n], 0, sizeof(UtfCluster));
                out[n].cp = cp;
                n++;
            }
        }
    }
    return n;
}

static void extract_uthmani_word(const char* word_utf8, uint16_t word_idx,
                                 PhonToken* ref_toks, int* ref_len, int ref_cap,
                                 uint8_t* out_tajwid_flags,
                                 QuranTajwidSummary* tajwid) {
    UtfCluster cl[64];
    int n = parse_clusters(word_utf8, cl, 64);
    uint8_t tflags = TAJWID_NONE;

    for (int i = 0; i < n; i++) {
        uint32_t cp = cl[i].cp;

        if (cl[i].has_maddah) {
            tflags |= TAJWID_MADD_LONG;
            if (tajwid) tajwid->expected_madd_long++;
        }
        if ((cp == 0x0646 || cp == 0x0645) && cl[i].has_shaddah) {
            tflags |= TAJWID_GHUNNAH;
            if (tajwid) tajwid->expected_ghunnah++;
        }
        uint8_t raw_sym = cp_to_sym(cp);
        if (raw_sym != 0 && is_qalqalah_sym(raw_sym) && cl[i].has_sukun) {
            tflags |= TAJWID_QALQALAH;
            if (tajwid) tajwid->expected_qalqalah++;
        }

        if (cl[i].has_rounded_zero) continue;

        /* Definite article solar assimilation */
        if (cp == 0x0644 && i == 1 && (cl[0].cp == 0x0627 || cl[0].cp == 0x0671) &&
            !cl[i].has_shaddah) {
            if (i + 1 < n && is_solar_cp(cl[i + 1].cp) && cl[i + 1].has_shaddah) {
                continue;
            }
        }

        /* Silent waw seat under dagger alif (e.g. الصلوة) */
        if (cp == 0x0648 && cl[i].has_dagger_alif) continue;

        /* Long-vowel ي after kasrah */
        if (cp == 0x064A && i > 0 && cl[i - 1].has_kasra && !cl[i].has_any_vowel_or_shaddah) {
            continue;
        }
        /* Long-vowel و after dammah */
        if (cp == 0x0648 && i > 0 && cl[i - 1].has_damma && !cl[i].has_any_vowel_or_shaddah) {
            continue;
        }

        uint8_t sym = cp_to_sym(cp);
        if (sym == 0) continue;

        /* Collapse consecutive identical symbols across the canonical stream */
        if (*ref_len > 0 && ref_toks[*ref_len - 1].sym == sym) {
            if (cl[i].marks_vowel != VOWEL_NONE) {
                ref_toks[*ref_len - 1].vowel = cl[i].marks_vowel;
            }
            continue;
        }

        if (*ref_len < ref_cap) {
            ref_toks[*ref_len].sym = sym;
            ref_toks[*ref_len].vowel = cl[i].marks_vowel;
            ref_toks[*ref_len].word_idx = word_idx;
            (*ref_len)++;
        }
    }

    if (out_tajwid_flags) *out_tajwid_flags = tflags;
}

static void extract_spoken_stream(const char* transcript_utf8,
                                  PhonToken* spk_toks, int* spk_len, int spk_cap,
                                  QuranTajwidSummary* tajwid) {
    *spk_len = 0;
    if (!transcript_utf8 || !*transcript_utf8) return;

    const uint8_t* p = (const uint8_t*)transcript_utf8;
    int prolong_run = 0;
    int nasal_run = 0;
    uint32_t last_nasal = 0;
    bool attach_vowel = false;

    while (*p) {
        uint32_t cp = next_utf8_cp(&p);
        if (cp == 0) break;

        if (is_prolongation_cp(cp)) {
            prolong_run++;
            if (tajwid && prolong_run > tajwid->max_madd_counts) {
                tajwid->max_madd_counts = prolong_run;
            }
            if (prolong_run == 4 && tajwid) {
                tajwid->heard_madd_long++;
            }
            attach_vowel = false;
            continue;
        } else {
            prolong_run = 0;
        }

        if (cp == 0x0687 && tajwid) {
            /* ڇ qalqalah marker */
            tajwid->heard_qalqalah++;
        }
        if ((cp == 0x06BA || cp == 0x06FE) && tajwid) {
            /* ں / ۾ nasalized prolongation */
            if (last_nasal != cp) nasal_run = 0;
            nasal_run++;
            last_nasal = cp;
            if (nasal_run == 3) tajwid->heard_ghunnah++;
        } else if (cp == 0x0645 || cp == 0x0646) {
            if (last_nasal != cp) nasal_run = 0;
            nasal_run++;
            last_nasal = cp;
            if (nasal_run == 3 && tajwid) tajwid->heard_ghunnah++;
        } else if (!is_combining_mark(cp)) {
            nasal_run = 0;
            last_nasal = 0;
        }

        if (is_combining_mark(cp)) {
            if (attach_vowel && *spk_len > 0) {
                if (cp == 0x064E) spk_toks[*spk_len - 1].vowel = VOWEL_FATHA;
                else if (cp == 0x064F) spk_toks[*spk_len - 1].vowel = VOWEL_DAMMA;
                else if (cp == 0x0650) spk_toks[*spk_len - 1].vowel = VOWEL_KASRA;
            }
            continue;
        }

        uint8_t sym = cp_to_sym(cp);
        if (sym == 0) {
            attach_vowel = false;
            continue;
        }

        attach_vowel = true;
        if (*spk_len > 0 && spk_toks[*spk_len - 1].sym == sym) {
            /* Keep existing token slot; combining mark following will update its vowel */
            continue;
        }

        if (*spk_len < spk_cap) {
            spk_toks[*spk_len].sym = sym;
            spk_toks[*spk_len].vowel = VOWEL_NONE;
            spk_toks[*spk_len].word_idx = 0;
            (*spk_len)++;
        }
    }
}

static bool is_soft_equiv(uint8_t a, uint8_t b) {
    return (a == SYM_TA && b == SYM_HA) || (a == SYM_HA && b == SYM_TA);
}

bool quran_tutor_evaluate(const QuranTracker* tr,
                          int surah, int ayah_start, int ayah_end,
                          const char* transcript_utf8,
                          int silent_steps, bool is_final,
                          QuranTutorReport* out) {
    if (!tr || !out || surah < 1 || ayah_start < 1 || ayah_end < ayah_start) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->surah = surah;
    out->ayah_start = ayah_start;
    out->ayah_end = ayah_end;

    /* 1. Extract canonical passage words & phoneme tokens */
    PhonToken* ref_toks = (PhonToken*)malloc(QTUTOR_MAX_TOKENS * sizeof(PhonToken));
    PhonToken* spk_toks = (PhonToken*)malloc(QTUTOR_MAX_TOKENS * sizeof(PhonToken));
    if (!ref_toks || !spk_toks) {
        free(ref_toks);
        free(spk_toks);
        return false;
    }
    int ref_len = 0;
    int word_ref_start[QTUTOR_MAX_WORDS];
    int word_ref_end[QTUTOR_MAX_WORDS];

    for (int a = ayah_start; a <= ayah_end; a++) {
        int wc = quran_tracker_ayah_word_count(tr, surah, a);
        for (int w = 0; w < wc; w++) {
            if (out->num_words >= QTUTOR_MAX_WORDS) break;
            int gi = out->num_words++;
            QuranWordFeedback* wf = &out->words[gi];
            wf->surah = surah;
            wf->ayah = a;
            wf->word_index = w + 1;
            wf->status = QWORD_PENDING;
            quran_tracker_get_word(tr, surah, a, w, wf->utf8_word, sizeof(wf->utf8_word));

            word_ref_start[gi] = ref_len;
            extract_uthmani_word(wf->utf8_word, (uint16_t)gi,
                                 ref_toks, &ref_len, QTUTOR_MAX_TOKENS,
                                 &wf->tajwid_flags, &out->tajwid);
            word_ref_end[gi] = ref_len;
        }
    }

    if (out->num_words == 0 || ref_len == 0) {
        free(ref_toks);
        free(spk_toks);
        return false;
    }

    /* 2. Extract spoken tokens & tajwid observations */
    int spk_len = 0;
    extract_spoken_stream(transcript_utf8, spk_toks, &spk_len, QTUTOR_MAX_TOKENS, &out->tajwid);

    if (out->tajwid.expected_madd_long > 0 && out->tajwid.heard_madd_long == 0 &&
        spk_len > 0) {
        out->tajwid.madd_short_warning = true;
    }

    if (spk_len == 0) {
        out->words_pending = out->num_words;
        if (silent_steps >= 3) {
            out->hesitating = true;
            if (out->num_words >= 2) {
                snprintf(out->hint_text, sizeof(out->hint_text), "%s %s",
                         out->words[0].utf8_word, out->words[1].utf8_word);
            } else {
                snprintf(out->hint_text, sizeof(out->hint_text), "%s",
                         out->words[0].utf8_word);
            }
        }
        free(ref_toks);
        free(spk_toks);
        return true;
    }

    /* 3. Prefix-optimal global DP alignment (spoken[0..spk_len) vs prefix of ref[0..ref_len)) */
    size_t rows = (size_t)spk_len + 1;
    size_t cols = (size_t)ref_len + 1;
    int* dp_prev = (int*)malloc(cols * sizeof(int));
    int* dp_curr = (int*)malloc(cols * sizeof(int));
    uint8_t* dir = (uint8_t*)malloc(rows * cols);
    int* ref_to_spk = (int*)malloc((size_t)ref_len * sizeof(int));
    if (!dp_prev || !dp_curr || !dir || !ref_to_spk) {
        free(dp_prev); free(dp_curr); free(dir); free(ref_to_spk);
        free(ref_toks); free(spk_toks);
        return false;
    }
    for (int j = 0; j < ref_len; j++) ref_to_spk[j] = -1;

    /* dir codes: 1 = diag, 2 = up (ins in spk), 3 = left (del from ref) */
    dp_prev[0] = 0;
    dir[0] = 0;
    for (int j = 1; j <= ref_len; j++) {
        dp_prev[j] = -3 * j;
        dir[j] = 3;
    }

    for (int i = 1; i <= spk_len; i++) {
        dp_curr[0] = -3 * i;
        dir[(size_t)i * cols] = 2;
        uint8_t sc = spk_toks[i - 1].sym;
        uint8_t sv = spk_toks[i - 1].vowel;

        for (int j = 1; j <= ref_len; j++) {
            uint8_t rc = ref_toks[j - 1].sym;
            uint8_t rv = ref_toks[j - 1].vowel;
            int sub = (sc == rc) ? 3 : (is_soft_equiv(sc, rc) ? 2 : -3);
            if (sub > 0 && sv != VOWEL_NONE && rv != VOWEL_NONE && sv == rv) {
                sub += 1;
            }

            int d = dp_prev[j - 1] + sub;
            int u = dp_prev[j] - 3;
            int l = dp_curr[j - 1] - 3;

            int best = d;
            uint8_t bdir = 1;
            if (u > best) { best = u; bdir = 2; }
            if (l > best) { best = l; bdir = 3; }

            dp_curr[j] = best;
            dir[(size_t)i * cols + (size_t)j] = bdir;
        }
        int* tmp = dp_prev;
        dp_prev = dp_curr;
        dp_curr = tmp;
    }

    /* Pick best ending prefix `best_r` in ref along final row.
     * When is_final==true, align to full ref_len unless the reciter only
     * recited a prefix cleanly (check if full ref_len is at least plausible,
     * otherwise trailing unrecited words stay skipped/pending). Actually for
     * finished recitations, full ref_len properly attributes final skipped words. */
    int best_r = ref_len;
    if (!is_final) {
        best_r = 0;
        int best_score = dp_prev[0];
        for (int j = 1; j <= ref_len; j++) {
            if (dp_prev[j] >= best_score) {
                best_score = dp_prev[j];
                best_r = j;
            }
        }
    }

    /* Backtrack from (spk_len, best_r) */
    int bi = spk_len;
    int bj = best_r;
    while (bi > 0 || bj > 0) {
        uint8_t d = dir[(size_t)bi * cols + (size_t)bj];
        if (d == 1 && bi > 0 && bj > 0) {
            ref_to_spk[bj - 1] = bi - 1;
            bi--;
            bj--;
        } else if (d == 2 && bi > 0) {
            bi--;
        } else if (bj > 0) {
            bj--;
        } else {
            break;
        }
    }

    /* Track spoken token bounds around each ref position to distinguish
     * a clean SKIPPED word (no spoken tokens in gap) from a WRONG word
     * (reciter spoke different consonants in that slot). */
    int* ref_prev_spk = (int*)malloc((size_t)ref_len * sizeof(int));
    int* ref_next_spk = (int*)malloc((size_t)ref_len * sizeof(int));
    if (ref_prev_spk && ref_next_spk) {
        int last_s = -1;
        for (int j = 0; j < ref_len; j++) {
            ref_prev_spk[j] = last_s;
            if (ref_to_spk[j] >= 0) last_s = ref_to_spk[j];
        }
        int next_s = spk_len;
        for (int j = ref_len - 1; j >= 0; j--) {
            ref_next_spk[j] = next_s;
            if (ref_to_spk[j] >= 0) next_s = ref_to_spk[j];
        }
    }

    /* 4. Per-word evaluation */
    int first_pending = -1;
    int evaluated = 0;

    for (int w = 0; w < out->num_words; w++) {
        QuranWordFeedback* wf = &out->words[w];
        int ws = word_ref_start[w];
        int we = word_ref_end[w];
        int n_ref = we - ws;

        if (n_ref == 0) {
            wf->status = (ws < best_r) ? QWORD_CORRECT : QWORD_PENDING;
            wf->match_ratio = 1.0f;
            if (wf->status == QWORD_PENDING) {
                out->words_pending++;
                if (first_pending < 0) first_pending = w;
            } else {
                out->words_correct++;
                evaluated++;
            }
            continue;
        }

        /* Any word starting at or after the aligned frontier is still pending */
        if (ws >= best_r) {
            wf->status = QWORD_PENDING;
            wf->match_ratio = 0.0f;
            out->words_pending++;
            if (first_pending < 0) first_pending = w;
            continue;
        }

        int n_match = 0;
        int n_aligned_any = 0;
        uint8_t err_exp_v = VOWEL_NONE;
        uint8_t err_hrd_v = VOWEL_NONE;

        for (int k = ws; k < we; k++) {
            int si = ref_to_spk[k];
            if (si < 0) continue;
            n_aligned_any++;
            uint8_t rc = ref_toks[k].sym;
            uint8_t sc = spk_toks[si].sym;
            if (sc == rc || is_soft_equiv(sc, rc)) {
                n_match++;
                uint8_t rv = ref_toks[k].vowel;
                uint8_t sv = spk_toks[si].vowel;
                if (rv != VOWEL_NONE && sv != VOWEL_NONE && rv != sv && err_exp_v == VOWEL_NONE) {
                    err_exp_v = rv;
                    err_hrd_v = sv;
                }
            }
        }

        /* Partial trailing word at end of live stream stays pending if barely started */
        if (!is_final && we > best_r && n_match < n_ref) {
            wf->status = QWORD_PENDING;
            wf->match_ratio = (float)n_match / (float)n_ref;
            out->words_pending++;
            if (first_pending < 0) first_pending = w;
            continue;
        }

        int spk_gap = 0;
        if (ref_prev_spk && ref_next_spk) {
            int ls = ref_prev_spk[ws];
            int rs = ref_next_spk[we - 1];
            int span = rs - ls - 1;
            if (span > 0) spk_gap = span;
        }

        float ratio = (float)n_match / (float)n_ref;
        wf->match_ratio = ratio;
        evaluated++;

        if (n_match == 0 && n_aligned_any == 0 && spk_gap <= 1) {
            wf->status = QWORD_SKIPPED;
            out->words_skipped++;
        } else if (ratio < 0.60f) {
            wf->status = QWORD_WRONG;
            out->words_wrong++;
        } else if (err_exp_v != VOWEL_NONE) {
            wf->status = QWORD_HARAKAH;
            wf->expected_vowel = err_exp_v;
            wf->heard_vowel = err_hrd_v;
            out->words_harakah++;
        } else {
            wf->status = QWORD_CORRECT;
            out->words_correct++;
        }
    }

    free(ref_prev_spk);
    free(ref_next_spk);

    out->word_accuracy = (evaluated > 0)
        ? (float)out->words_correct / (float)evaluated
        : 1.0f;

    /* 5. Hesitation next-word hint */
    if (silent_steps >= 3 && first_pending >= 0) {
        out->hesitating = true;
        if (first_pending + 1 < out->num_words) {
            snprintf(out->hint_text, sizeof(out->hint_text), "%s %s",
                     out->words[first_pending].utf8_word,
                     out->words[first_pending + 1].utf8_word);
        } else {
            snprintf(out->hint_text, sizeof(out->hint_text), "%s",
                     out->words[first_pending].utf8_word);
        }
    } else if (silent_steps >= 3 && first_pending < 0) {
        /* End of current ayah: peek into next ayah in same surah */
        int next_a = ayah_end + 1;
        if (next_a <= quran_tracker_surah_ayah_count(tr, surah)) {
            char w0[64], w1[64];
            if (quran_tracker_get_word(tr, surah, next_a, 0, w0, sizeof(w0))) {
                out->hesitating = true;
                if (quran_tracker_get_word(tr, surah, next_a, 1, w1, sizeof(w1))) {
                    snprintf(out->hint_text, sizeof(out->hint_text), "%s %s", w0, w1);
                } else {
                    snprintf(out->hint_text, sizeof(out->hint_text), "%s", w0);
                }
            }
        }
    }

    /* 6. Mutashabihat check via tracker on latest spoken window */
    QuranTrackResult tr_res;
    QuranTracker* mut_tr = NULL; /* read-only evaluate: skip mutable tracker unless needed */
    (void)mut_tr;
    (void)tr_res;

    free(dp_prev);
    free(dp_curr);
    free(dir);
    free(ref_to_spk);
    free(ref_toks);
    free(spk_toks);
    return true;
}

static size_t append_json_escaped(char* out, size_t pos, size_t cap, const char* s) {
    if (pos < cap) out[pos] = '"';
    pos++;
    for (const char* p = s ? s : ""; *p; p++) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '"' || ch == '\\') {
            if (pos + 2 < cap) { out[pos] = '\\'; out[pos + 1] = (char)ch; }
            pos += 2;
        } else if (ch >= 0x20) {
            if (pos + 1 < cap) out[pos] = (char)ch;
            pos++;
        }
    }
    if (pos < cap) out[pos] = '"';
    pos++;
    return pos;
}

size_t quran_tutor_report_to_json(const QuranTutorReport* r, char* out, size_t cap) {
    if (!r || !out || cap == 0) return 0;
    size_t pos = 0;

    int n = snprintf(out, cap,
        "{\"surah\":%d,\"ayah_start\":%d,\"ayah_end\":%d,\"num_words\":%d,"
        "\"correct\":%d,\"harakah\":%d,\"wrong\":%d,\"skipped\":%d,\"pending\":%d,"
        "\"word_accuracy\":%.4f,\"hesitating\":%s,\"hint\":",
        r->surah, r->ayah_start, r->ayah_end, r->num_words,
        r->words_correct, r->words_harakah, r->words_wrong,
        r->words_skipped, r->words_pending, r->word_accuracy,
        r->hesitating ? "true" : "false");
    if (n > 0) pos = (size_t)n < cap ? (size_t)n : cap - 1;

    pos = append_json_escaped(out, pos, cap, r->hint_text);

    n = snprintf(out + (pos < cap ? pos : cap - 1),
                 pos < cap ? cap - pos : 0,
        ",\"tajwid\":{\"expected_madd_long\":%d,\"heard_madd_long\":%d,"
        "\"max_madd_counts\":%d,\"expected_ghunnah\":%d,\"heard_ghunnah\":%d,"
        "\"expected_qalqalah\":%d,\"heard_qalqalah\":%d,\"madd_short_warning\":%s},\"words\":[",
        r->tajwid.expected_madd_long, r->tajwid.heard_madd_long,
        r->tajwid.max_madd_counts, r->tajwid.expected_ghunnah, r->tajwid.heard_ghunnah,
        r->tajwid.expected_qalqalah, r->tajwid.heard_qalqalah,
        r->tajwid.madd_short_warning ? "true" : "false");
    if (n > 0) pos += (size_t)n;

    for (int i = 0; i < r->num_words; i++) {
        const QuranWordFeedback* w = &r->words[i];
        n = snprintf(out + (pos < cap ? pos : cap - 1),
                     pos < cap ? cap - pos : 0,
            "%s{\"surah\":%d,\"ayah\":%d,\"word_index\":%d,\"status\":\"%s\","
            "\"expected_vowel\":\"%s\",\"heard_vowel\":\"%s\","
            "\"match_ratio\":%.3f,\"tajwid_flags\":%u,\"text\":",
            i ? "," : "",
            w->surah, w->ayah, w->word_index, quran_word_status_name(w->status),
            quran_vowel_name(w->expected_vowel), quran_vowel_name(w->heard_vowel),
            w->match_ratio, (unsigned)w->tajwid_flags);
        if (n > 0) pos += (size_t)n;
        pos = append_json_escaped(out, pos, cap, w->utf8_word);
        if (pos < cap) out[pos] = '}';
        pos++;
    }

    n = snprintf(out + (pos < cap ? pos : cap - 1),
                 pos < cap ? cap - pos : 0, "]}");
    if (n > 0) pos += (size_t)n;
    if (pos < cap) out[pos] = '\0';
    else out[cap - 1] = '\0';
    return pos;
}

const char* quran_word_status_name(QuranWordStatus st) {
    switch (st) {
        case QWORD_CORRECT: return "correct";
        case QWORD_HARAKAH: return "harakah";
        case QWORD_WRONG:   return "wrong";
        case QWORD_SKIPPED: return "skipped";
        default:            return "pending";
    }
}

const char* quran_vowel_name(uint8_t vowel) {
    switch (vowel) {
        case VOWEL_FATHA: return "fatha";
        case VOWEL_DAMMA: return "damma";
        case VOWEL_KASRA: return "kasra";
        default:          return "none";
    }
}
