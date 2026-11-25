/*
 * Automated C unit & stress tests for Quran Shazam Verse Tracker.
 * Runs with or without data/quran_index.bin; requires no ONNX Runtime.
 */

#include "quran_tracker.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

static const char* SKELETON_UTF8[28] = {
    "?",  "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
    "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
    "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"
};

static void skel_to_utf8(const uint8_t* skel, size_t n, char* out, size_t cap) {
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t c = skel[i];
        if (c < 1 || c > 27) continue;
        const char* s = SKELETON_UTF8[c];
        size_t slen = strlen(s);
        if (pos + slen + 1 > cap) break;
        memcpy(out + pos, s, slen);
        pos += slen;
    }
    out[pos] = '\0';
}

static uint32_t xorshift32(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void test_normalizer(void) {
    uint8_t a[256], b[256];
    const char* model_out =
        "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦمءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن";
    size_t na = quran_tracker_normalize_utf8(model_out, a, sizeof(a));
    CHECK(na > 10, "normalized fatiha model output too short");

    /* Expected: بسملهرحمنرحملحمدلهربلعلمن */
    const char* expected_utf8 = "بسملهرحمنرحملحمدلهربلعلمن";
    size_t nb = quran_tracker_normalize_utf8(expected_utf8, b, sizeof(b));
    CHECK(na == nb && memcmp(a, b, na) == 0,
          "fatiha normalizer mismatch vs canonical skeleton");

    /* Tajwid tokens (qalqalah ڇ, madd ۥ/ۦ, ghunnah ں/۾) */
    uint8_t tbuf[64];
    size_t nt = quran_tracker_normalize_utf8("قڇۥۥۥۥننننَںںں۾۾۾", tbuf, sizeof(tbuf));
    /* Expected: ق(20), ن(24), م(23) */
    CHECK(nt == 3 && tbuf[0] == 20 && tbuf[1] == 24 && tbuf[2] == 23,
          "tajwid mark normalization failed");

    printf("PASS: tracker_normalizer\n");
}

static bool skel_contains(const uint8_t* hay, size_t hlen,
                          const uint8_t* needle, size_t nlen) {
    if (!hay || !needle || nlen == 0 || hlen < nlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static bool ayah_matches_query(const QuranTracker* tr, int pred_s, int pred_a,
                               int exp_s, int exp_a,
                               const uint8_t* qskel, size_t qlen) {
    if (pred_s == exp_s && pred_a == exp_a) return true;
    size_t plen = 0;
    const uint8_t* pskel = quran_tracker_ayah_skel(tr, pred_s, pred_a, &plen);
    return skel_contains(pskel, plen, qskel, qlen);
}

static void test_full_quran_index(const char* index_path) {
    QuranTracker* tr = quran_tracker_load(index_path);
    CHECK(tr != NULL, "failed to load quran_index.bin");
    if (!tr) return;

    CHECK(quran_tracker_num_ayahs(tr) == 6236, "expected 6236 ayahs");

    /* Verify Al-Fatihah 1:1..1:7 skeleton matches Fatiha model output */
    uint8_t fatiha_model_skel[256];
    const char* fatiha_model =
        "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦمءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن"
        "حمَاانِررَحِۦۦۦۦمَاالِكِيَومِددِۦۦۦۦن"
        "ءِييَااكَنَعبُدُوَءِييَااكَنَستَعِۦۦۦۦن"
        "هدِنَصصِرَااطَلمُستَقِۦۦۦۦم"
        "صِرَااطَللَذِۦۦۦۦنَءَنعَمتَعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن";
    size_t fml = quran_tracker_normalize_utf8(fatiha_model, fatiha_model_skel,
                                              sizeof(fatiha_model_skel));
    CHECK(fml > 80, "fatiha model skeleton too short");

    QuranTrackResult res;
    quran_tracker_reset(tr);
    CHECK(quran_tracker_update(tr, fatiha_model, &res), "update failed on fatiha");
    CHECK(res.state == QURAN_TRACK_LOCKED && res.surah == 1 && res.ayah == 7,
          "expected LOCKED on Al-Fatihah 1:7");
    printf("PASS: fatiha_full_lock (1:7, score=%.3f, margin=%.3f, %.3f ms)\n",
           res.score, res.margin, res.query_ms);

    /* Mutashabihat test: 55:13 isolated must be AMBIGUOUS (appears 31 times in surah 55) */
    size_t r13_len = 0;
    const uint8_t* r13 = quran_tracker_ayah_skel(tr, 55, 13, &r13_len);
    CHECK(r13 != NULL && r13_len > 10, "55:13 missing");
    char qbuf[1024];
    skel_to_utf8(r13, r13_len, qbuf, sizeof(qbuf));
    quran_tracker_reset(tr);
    quran_tracker_update(tr, qbuf, &res);
    CHECK(res.state == QURAN_TRACK_AMBIGUOUS && res.surah == 55,
          "expected 55:13 isolated to report AMBIGUOUS in surah 55");
    printf("PASS: mutashabihat_ambiguity (55:13 -> state=%d, %d:%d alt=%d:%d)\n",
           (int)res.state, res.surah, res.ayah, res.alt_surah, res.alt_ayah);

    /* Stress test: 200 random ayahs (len >= 16) across all 114 surahs, clean + 15% noise */
    uint32_t rng = 0x12345678U;
    int tested = 0, clean_ok = 0, noisy_ok = 0;
    double total_ms = 0.0;
    int queries = 0;

    for (int iter = 0; iter < 1500 && tested < 200; iter++) {
        int s = (int)(xorshift32(&rng) % 114U) + 1;
        int a = (int)(xorshift32(&rng) % 286U) + 1;
        size_t alen = 0;
        const uint8_t* askel = quran_tracker_ayah_skel(tr, s, a, &alen);
        if (!askel || alen < 16) continue;

        /* Take up to 44 chars from an arbitrary offset within the ayah */
        size_t qoff = (alen > 28) ? (size_t)(xorshift32(&rng) % (uint32_t)(alen - 20)) : 0;
        size_t qn = alen - qoff;
        if (qn > 44) qn = 44;
        if (qn < 16) continue;

        /* 1. Clean substring */
        skel_to_utf8(askel + qoff, qn, qbuf, sizeof(qbuf));
        quran_tracker_reset(tr);
        quran_tracker_update(tr, qbuf, &res);
        total_ms += res.query_ms;
        queries++;
        if (res.state != QURAN_TRACK_SEARCHING &&
            ayah_matches_query(tr, res.surah, res.ayah, s, a, askel + qoff, qn)) {
            clean_ok++;
        } else {
            fprintf(stderr, "  clean miss: exp=%d:%d (qn=%zu) got=%d:%d state=%d score=%.3f\n",
                    s, a, qn, res.surah, res.ayah, (int)res.state, res.score);
        }

        /* 2. 15% synthetic corruption (substitutions + deletions + insertions) */
        uint8_t noisy[128];
        size_t nn = 0;
        for (size_t i = 0; i < qn && nn + 2 < sizeof(noisy); i++) {
            uint32_t r = xorshift32(&rng) % 100U;
            if (r < 5U) {
                /* 5% deletion */
                continue;
            } else if (r < 10U) {
                /* 5% substitution */
                noisy[nn++] = (uint8_t)((xorshift32(&rng) % 27U) + 1U);
            } else if (r < 15U) {
                /* 5% insertion */
                noisy[nn++] = askel[qoff + i];
                noisy[nn++] = (uint8_t)((xorshift32(&rng) % 27U) + 1U);
            } else {
                noisy[nn++] = askel[qoff + i];
            }
        }
        skel_to_utf8(noisy, nn, qbuf, sizeof(qbuf));
        quran_tracker_reset(tr);
        quran_tracker_update(tr, qbuf, &res);
        total_ms += res.query_ms;
        queries++;
        if (res.state != QURAN_TRACK_SEARCHING &&
            ayah_matches_query(tr, res.surah, res.ayah, s, a, askel + qoff, qn)) {
            noisy_ok++;
        }

        tested++;
    }

    double clean_acc = 100.0 * (double)clean_ok / (double)tested;
    double noisy_acc = 100.0 * (double)noisy_ok / (double)tested;
    double avg_ms = total_ms / (double)queries;
    printf("Stress 200 ayahs: clean=%.1f%% (%d/%d), 15%%-noise=%.1f%% (%d/%d), avg=%.3f ms/query\n",
           clean_acc, clean_ok, tested, noisy_acc, noisy_ok, tested, avg_ms);
    CHECK(clean_acc >= 99.0, "clean Top-1 accuracy < 99%");
    CHECK(noisy_acc >= 95.0, "15%-noise Top-1 accuracy < 95%");
    CHECK(avg_ms < 1.0, "average tracker query latency >= 1.0 ms");

    /* Negative test: 50 random gibberish skeleton strings -> 0 false locks */
    int false_locks = 0;
    for (int iter = 0; iter < 50; iter++) {
        uint8_t gib[36];
        for (int i = 0; i < 36; i++) {
            gib[i] = (uint8_t)((xorshift32(&rng) % 27U) + 1U);
        }
        skel_to_utf8(gib, 36, qbuf, sizeof(qbuf));
        quran_tracker_reset(tr);
        quran_tracker_update(tr, qbuf, &res);
        if (res.state == QURAN_TRACK_LOCKED) false_locks++;
    }
    printf("Negative 50 gibberish queries: false_locks=%d/50\n", false_locks);
    CHECK(false_locks == 0, "expected 0 false LOCKED on random gibberish");

    quran_tracker_free(tr);
}

int main(int argc, char** argv) {
    test_normalizer();
    if (argc >= 2 && argv[1][0]) {
        test_full_quran_index(argv[1]);
    } else {
        printf("SKIP: quran_index.bin not passed (run `make index` to enable full stress tests)\n");
    }
    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("ALL TRACKER TESTS PASSED\n");
    return 0;
}
