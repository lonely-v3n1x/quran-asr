/*
 * Automated Non-Hafiz Fault-Injection Tests for Quran Reciter Tutor.
 * Exercises clean master transcription + 5 synthetic faults + JSON serialization.
 */

#include "quran_tutor.h"
#include <stdio.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        printf("SKIP: quran_index.bin not passed (run `make index` first)\n");
        return 0;
    }

    QuranTracker* tr = quran_tracker_load(argv[1]);
    CHECK(tr != NULL, "failed to load quran_index.bin");
    if (!tr) return 1;

    QuranTutorReport rep;

    /* 1. Untouched Al-Fatihah (1:1-7) real Zipformer2 transcript */
    const char* fatiha_clean =
        "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦمءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن"
        "حمَاانِررَحِۦۦۦۦمَاالِكِيَومِددِۦۦۦۦن"
        "ءِييَااكَنَعبُدُوَءِييَااكَنَستَعِۦۦۦۦن"
        "هدِنَصصِرَااطَلمُستَقِۦۦۦۦم"
        "صِرَااطَللَذِۦۦۦۦنَءَنعَمتَعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن";

    CHECK(quran_tutor_evaluate(tr, 1, 1, 7, fatiha_clean, 0, true, &rep),
          "evaluate fatiha_clean failed");
    for (int i = 0; i < rep.num_words; i++) {
        if (rep.words[i].status != QWORD_CORRECT) {
            printf("  debug word %d (%d:%d %s): status=%s ratio=%.2f exp=%s hrd=%s\n",
                   i, rep.words[i].surah, rep.words[i].ayah, rep.words[i].utf8_word,
                   quran_word_status_name(rep.words[i].status), rep.words[i].match_ratio,
                   quran_vowel_name(rep.words[i].expected_vowel),
                   quran_vowel_name(rep.words[i].heard_vowel));
        }
    }
    CHECK(rep.words_wrong == 0 && rep.words_skipped == 0 && rep.words_harakah == 0,
          "expected 0 faults on clean Al-Fatihah");
    CHECK(rep.word_accuracy >= 0.95f, "expected >=95% word accuracy on clean Al-Fatihah");
    CHECK(rep.tajwid.heard_madd_long > 0 && !rep.tajwid.madd_short_warning,
          "expected long madd detected on Al-Fatihah");
    printf("PASS: clean_fatiha (%d/%d correct, acc=%.3f, max_madd=%d)\n",
           rep.words_correct, rep.num_words, rep.word_accuracy, rep.tajwid.max_madd_counts);

    /* 2. Fault 1 — Word Skip: omit الرَّحْمَٰنِ (word 3) from 1:1 */
    const char* skip_1_1 = "بِسمِللَااهِررَحِۦۦۦۦم";
    CHECK(quran_tutor_evaluate(tr, 1, 1, 1, skip_1_1, 0, true, &rep), "evaluate skip failed");
    CHECK(rep.num_words == 4, "expected 4 words in 1:1");
    CHECK(rep.words[0].status == QWORD_CORRECT &&
          rep.words[1].status == QWORD_CORRECT &&
          rep.words[2].status == QWORD_SKIPPED &&
          rep.words[3].status == QWORD_CORRECT,
          "expected word 3 QWORD_SKIPPED and others QWORD_CORRECT");
    printf("PASS: fault_word_skip (1:1 word 3 -> %s)\n",
           quran_word_status_name(rep.words[2].status));

    /* 3. Fault 2 — Word Substitution: replace نَسْتَعِينُ (word 4 of 1:5) with يَعْلَمُونَ */
    const char* wrong_1_5 = "ءِييَااكَنَعبُدُوَءِييَااكَيَعلَمُۥۥنَ";
    CHECK(quran_tutor_evaluate(tr, 1, 5, 5, wrong_1_5, 0, true, &rep), "evaluate wrong failed");
    CHECK(rep.num_words == 4, "expected 4 words in 1:5");
    CHECK(rep.words[3].status == QWORD_WRONG, "expected word 4 QWORD_WRONG");
    printf("PASS: fault_word_wrong (1:5 word 4 -> %s)\n",
           quran_word_status_name(rep.words[3].status));

    /* 4. Fault 3 — Single Harakah Error: أنعمتَ -> أنعمتُ in 1:7 */
    const char* harakah_1_7 =
        "صِرَااطَللَذِۦۦۦۦنَءَنعَمتُعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن";
    CHECK(quran_tutor_evaluate(tr, 1, 7, 7, harakah_1_7, 0, true, &rep), "evaluate harakah failed");
    CHECK(rep.words[2].status == QWORD_HARAKAH, "expected 1:7 word 3 QWORD_HARAKAH");
    CHECK(rep.words[2].expected_vowel == 1 && rep.words[2].heard_vowel == 2,
          "expected fatha -> damma mismatch on 1:7 word 3");
    CHECK(rep.words_wrong == 0 && rep.words_skipped == 0,
          "expected no spurious wrong/skipped words on harakah test");
    printf("PASS: fault_harakah (1:7 word 3 -> %s, exp=%s heard=%s)\n",
           quran_word_status_name(rep.words[2].status),
           quran_vowel_name(rep.words[2].expected_vowel),
           quran_vowel_name(rep.words[2].heard_vowel));

    /* 5. Fault 4 — Shortened Madd Lazim: الضَّآلِّينَ with short vowel only */
    const char* short_madd_1_7 =
        "صِرَااطَللَذِنَءَنعَمتَعَلَيهِمغَيرِلمَغضُبِعَلَيهِموَلَضضَالِن";
    CHECK(quran_tutor_evaluate(tr, 1, 7, 7, short_madd_1_7, 0, true, &rep), "evaluate madd failed");
    CHECK(rep.tajwid.expected_madd_long > 0 && rep.tajwid.madd_short_warning,
          "expected madd_short_warning on shortened الضَّآلِّينَ");
    printf("PASS: fault_short_madd (expected=%d, heard=%d, warn=%d)\n",
           rep.tajwid.expected_madd_long, rep.tajwid.heard_madd_long,
           rep.tajwid.madd_short_warning ? 1 : 0);

    /* 6. Fault 5 — Hesitation Hint: stop after الحمد لله in 1:2 with silent_steps=4 */
    const char* partial_1_2 = "ءَلحَمدُلِللَااهِ";
    CHECK(quran_tutor_evaluate(tr, 1, 2, 2, partial_1_2, 4, false, &rep), "evaluate hint failed");
    CHECK(rep.hesitating && strstr(rep.hint_text, "رَب") != NULL,
          "expected hesitation hint containing رَبِّ");
    CHECK(rep.words[2].status == QWORD_PENDING && rep.words[3].status == QWORD_PENDING,
          "expected trailing words QWORD_PENDING");
    printf("PASS: hesitation_hint (hint=%s)\n", rep.hint_text);

    /* 7. JSON serialization check */
    char json_buf[8192];
    size_t jlen = quran_tutor_report_to_json(&rep, json_buf, sizeof(json_buf));
    CHECK(jlen > 50 && strstr(json_buf, "\"hesitating\":true") != NULL,
          "JSON serialization sanity failed");
    printf("PASS: tutor_json_serialization (%zu bytes)\n", jlen);

    quran_tracker_free(tr);
    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("ALL TUTOR TESTS PASSED\n");
    return 0;
}
