/*
 * Quran ASR - Headless Streaming CLI + Shazam Verse Tracker
 *
 * Zero-GUI CLI frontend powered by libquran_asr and miniaudio:
 *   --file <raw>   headless float32 16 kHz mono validation run
 *   --wav  <audio> decode WAV/FLAC/MP3/OGG via miniaudio and stream
 *   --mic          real-time microphone capture (Ctrl+C to stop & flush)
 *   --track        enable real-time 6,236-ayah Shazam verse tracking
 */

#define _POSIX_C_SOURCE 200809L

#include "quran_asr.h"
#include "quran_tracker.h"
#include "quran_tutor.h"
#include "fbank.h"
#include "wav_io.h"
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio.h>

#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FEED_CHUNK_SAMPLES 1600 /* 100 ms at 16 kHz */
#define RING_DROP_GRANULE FEED_CHUNK_SAMPLES
#define DEFAULT_MODEL_PATH "models/zipformer_p_arabic_v3.1.int8.onnx"
#define DEFAULT_TOKENS_PATH "models/tokens.txt"
#define DEFAULT_INDEX_PATH "data/quran_index.bin"

static volatile sig_atomic_t g_stop_requested = 0;

static void handle_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

typedef struct {
    double fbank_sum_ms;
    double fbank_max_ms;
    double infer_sum_ms;
    double infer_max_ms;
    int steps;
    bool quiet;
    bool print_live;
    size_t last_printed_len;

    /* Optional Shazam verse tracker */
    QuranTracker* tracker;
    bool track_mode;
    QuranTrackResult last_track;
    bool have_track;
    int lock_step;
    double lock_audio_s;
    double track_sum_ms;
    double track_max_ms;
    int track_calls;

    /* Optional Reciter Tutor */
    bool tutor_mode;
    bool tutor_auto;
    bool tutor_json;
    int tutor_surah;
    int tutor_ayah0;
    int tutor_ayah1;
    size_t tutor_prev_tlen;
    int silent_steps;
} CliRunStats;

static const char* track_state_str(QuranTrackState st) {
    switch (st) {
        case QURAN_TRACK_LOCKED:    return "LOCKED";
        case QURAN_TRACK_AMBIGUOUS: return "AMBIGUOUS";
        default:                    return "SEARCHING";
    }
}

static void update_tracker_step(const QuranAsr* asr, CliRunStats* st) {
    if (!st || !st->tracker || !st->track_mode) return;

    QuranTrackResult res;
    if (!quran_tracker_update(st->tracker, quran_asr_get_transcript(asr), &res)) return;

    st->track_sum_ms += res.query_ms;
    if (res.query_ms > st->track_max_ms) st->track_max_ms = res.query_ms;
    st->track_calls++;

    if (res.state == QURAN_TRACK_LOCKED && st->lock_step == 0) {
        st->lock_step = quran_asr_get_step_count(asr);
        st->lock_audio_s = (double)quran_asr_get_total_samples(asr) / 16000.0;
    }

    bool changed = !st->have_track ||
                   res.state != st->last_track.state ||
                   res.surah != st->last_track.surah ||
                   res.ayah != st->last_track.ayah ||
                   res.word_index != st->last_track.word_index;

    st->last_track = res;
    st->have_track = true;

    if (changed && !st->quiet && res.state != QURAN_TRACK_SEARCHING) {
        fprintf(stderr, "[track step=%d] %s %d:%d (%s) w=%d/%d score=%.2f margin=%.2f\n",
                quran_asr_get_step_count(asr), track_state_str(res.state),
                res.surah, res.ayah, res.surah_name,
                res.word_index, res.word_count, res.score, res.margin);
    }
}

static void record_step_timings(const QuranAsr* asr, CliRunStats* st, int prev_steps) {
    int cur_steps = quran_asr_get_step_count(asr);
    if (cur_steps > prev_steps) {
        double fb = quran_asr_get_last_fbank_ms(asr);
        double inf = quran_asr_get_last_inference_ms(asr);
        st->fbank_sum_ms += fb;
        st->infer_sum_ms += inf;
        if (fb > st->fbank_max_ms) st->fbank_max_ms = fb;
        if (inf > st->infer_max_ms) st->infer_max_ms = inf;
        st->steps = cur_steps;
        update_tracker_step(asr, st);

        if (st->tutor_mode) {
            size_t tlen = strlen(quran_asr_get_transcript(asr));
            if (tlen > st->tutor_prev_tlen) {
                st->tutor_prev_tlen = tlen;
                st->silent_steps = 0;
            } else {
                st->silent_steps++;
            }
        }
    }
}

static void on_partial(const char* text, float confidence, void* user_data) {
    CliRunStats* st = (CliRunStats*)user_data;
    if (!st || !st->print_live || st->quiet || !text) return;
    size_t len = strlen(text);
    if (len > st->last_printed_len) {
        printf("%s", text + st->last_printed_len);
        fflush(stdout);
        st->last_printed_len = len;
    }
    (void)confidence;
}

static void print_bench_summary(const CliRunStats* st, int64_t total_samples) {
    if (st->steps <= 0) return;
    double audio_s = (double)total_samples / 16000.0;
    double avg_fb = st->fbank_sum_ms / (double)st->steps;
    double avg_inf = st->infer_sum_ms / (double)st->steps;
    double total_ms = st->fbank_sum_ms + st->infer_sum_ms + st->track_sum_ms;
    double rtf = (audio_s > 0.0) ? (total_ms / 1000.0) / audio_s : 0.0;
    printf("Bench: %d steps | audio=%.2f s | fbank avg=%.3f ms max=%.3f ms | "
           "infer avg=%.2f ms max=%.2f ms | RTF=%.4f\n",
           st->steps, audio_s, avg_fb, st->fbank_max_ms,
           avg_inf, st->infer_max_ms, rtf);
}

static void print_track_summary(const CliRunStats* st) {
    if (!st->tracker || !st->track_mode) return;
    const QuranTrackResult* r = &st->last_track;
    double avg_t = st->track_calls > 0 ? st->track_sum_ms / (double)st->track_calls : 0.0;
    printf("TRACK: state=%s surah=%d ayah=%d word=%d/%d score=%.3f margin=%.3f "
           "alt=%d:%d lock_step=%d lock_s=%.2f avg_track_ms=%.3f max_track_ms=%.3f\n",
           st->have_track ? track_state_str(r->state) : "SEARCHING",
           r->surah, r->ayah, r->word_index, r->word_count,
           r->score, r->margin, r->alt_surah, r->alt_ayah,
           st->lock_step, st->lock_audio_s, avg_t, st->track_max_ms);
    if (st->have_track && r->ayah_text && r->ayah_text[0]) {
        printf("AYAH: %s (%d:%d) - %s\n", r->surah_name, r->surah, r->ayah, r->ayah_text);
    }
}

static void print_tutor_summary(const QuranAsr* asr, const CliRunStats* st) {
    if (!st->tutor_mode || !st->tracker) return;
    int s = st->tutor_surah;
    int a0 = st->tutor_ayah0;
    int a1 = st->tutor_ayah1;
    if (st->tutor_auto && st->have_track && st->last_track.surah > 0) {
        s = st->last_track.surah;
        a0 = 1;
        a1 = st->last_track.ayah;
    }
    if (s <= 0 || a0 <= 0 || a1 < a0) return;

    QuranTutorReport rep;
    if (!quran_tutor_evaluate(st->tracker, s, a0, a1,
                              quran_asr_get_transcript(asr),
                              st->silent_steps, true, &rep)) {
        return;
    }

    printf("TUTOR: surah=%d ayah=%d-%d words=%d correct=%d harakah=%d wrong=%d skipped=%d "
           "pending=%d acc=%.3f madd_exp=%d madd_heard=%d max_madd=%d madd_warn=%d\n",
           rep.surah, rep.ayah_start, rep.ayah_end, rep.num_words,
           rep.words_correct, rep.words_harakah, rep.words_wrong,
           rep.words_skipped, rep.words_pending, rep.word_accuracy,
           rep.tajwid.expected_madd_long, rep.tajwid.heard_madd_long,
           rep.tajwid.max_madd_counts, rep.tajwid.madd_short_warning ? 1 : 0);

    if (st->tutor_json) {
        char jbuf[16384];
        quran_tutor_report_to_json(&rep, jbuf, sizeof(jbuf));
        printf("TUTOR_JSON: %s\n", jbuf);
    }
}

static const char* resolve_asset_path(const char* candidate, const char* fallback_dir,
                                      char* out, size_t out_size) {
    if (candidate && *candidate) {
        FILE* f = fopen(candidate, "rb");
        if (f) { fclose(f); return candidate; }
        const char* base = strrchr(candidate, '/');
        base = base ? base + 1 : candidate;

        snprintf(out, out_size, "%s/%s", fallback_dir, base);
        f = fopen(out, "rb");
        if (f) { fclose(f); return out; }

        const char* home = getenv("HOME");
        if (home && *home) {
            snprintf(out, out_size, "%s/Downloads/%s", home, base);
            f = fopen(out, "rb");
            if (f) { fclose(f); return out; }
        }
    }
    return candidate;
}

/* ============================================================
 * Microphone Ring Buffer (thread-safe)
 * ============================================================ */

typedef struct {
    ma_context context;
    ma_device device;
    float* ring_buffer;
    size_t ring_capacity;
    size_t ring_write_pos;
    size_t ring_read_pos;
    pthread_mutex_t mutex;
    bool running;
    bool device_ready;
    unsigned overflows;
    size_t dropped_samples;
} MicCapture;

static void mic_push(MicCapture* cap, const float* samples, size_t count) {
    if (!cap || !cap->ring_buffer || !samples || count == 0) return;

    pthread_mutex_lock(&cap->mutex);

    if (count >= cap->ring_capacity) {
        size_t keep = cap->ring_capacity - 1;
        size_t excess = count - keep;
        samples += excess;
        count = keep;
        cap->overflows++;
        cap->dropped_samples += excess;
    }

    size_t used = (cap->ring_write_pos + cap->ring_capacity - cap->ring_read_pos) %
                  cap->ring_capacity;
    size_t free_slots = cap->ring_capacity - used - 1;

    if (count > free_slots) {
        size_t need = count - free_slots;
        size_t drop = ((need + RING_DROP_GRANULE - 1) / RING_DROP_GRANULE) * RING_DROP_GRANULE;
        if (drop > used) drop = used;
        cap->ring_read_pos = (cap->ring_read_pos + drop) % cap->ring_capacity;
        cap->overflows += (unsigned)((drop + RING_DROP_GRANULE - 1) / RING_DROP_GRANULE);
        cap->dropped_samples += drop;
    }

    for (size_t i = 0; i < count; i++) {
        cap->ring_buffer[cap->ring_write_pos] = samples[i];
        cap->ring_write_pos = (cap->ring_write_pos + 1) % cap->ring_capacity;
    }

    pthread_mutex_unlock(&cap->mutex);
}

static size_t mic_pop(MicCapture* cap, float* out, size_t max_count) {
    if (!cap || !cap->ring_buffer || max_count == 0) return 0;

    pthread_mutex_lock(&cap->mutex);
    size_t available = (cap->ring_write_pos + cap->ring_capacity - cap->ring_read_pos) %
                       cap->ring_capacity;
    size_t to_read = available < max_count ? available : max_count;
    for (size_t i = 0; i < to_read; i++) {
        out[i] = cap->ring_buffer[cap->ring_read_pos];
        cap->ring_read_pos = (cap->ring_read_pos + 1) % cap->ring_capacity;
    }
    pthread_mutex_unlock(&cap->mutex);
    return to_read;
}

static void mic_stats(MicCapture* cap, unsigned* overflows, size_t* dropped) {
    pthread_mutex_lock(&cap->mutex);
    *overflows = cap->overflows;
    *dropped = cap->dropped_samples;
    pthread_mutex_unlock(&cap->mutex);
}

static void mic_data_cb(ma_device* dev, void* output, const void* input, ma_uint32 frame_count) {
    (void)output;
    MicCapture* cap = (MicCapture*)dev->pUserData;
    if (!cap || !cap->running || !input) return;
    mic_push(cap, (const float*)input, (size_t)frame_count * dev->capture.channels);
}

static bool mic_init(MicCapture* cap) {
    memset(cap, 0, sizeof(*cap));
    cap->ring_capacity = 16000 * 2;
    cap->ring_buffer = (float*)malloc(cap->ring_capacity * sizeof(float));
    if (!cap->ring_buffer) return false;
    pthread_mutex_init(&cap->mutex, NULL);

    if (ma_context_init(NULL, 0, NULL, &cap->context) != MA_SUCCESS) {
        pthread_mutex_destroy(&cap->mutex);
        free(cap->ring_buffer);
        cap->ring_buffer = NULL;
        return false;
    }

    ma_device_config cfg = ma_device_config_init(ma_device_type_capture);
    cfg.capture.format = ma_format_f32;
    cfg.capture.channels = 1;
    cfg.sampleRate = 16000;
    cfg.dataCallback = mic_data_cb;
    cfg.pUserData = cap;

    if (ma_device_init(&cap->context, &cfg, &cap->device) != MA_SUCCESS) {
        ma_context_uninit(&cap->context);
        pthread_mutex_destroy(&cap->mutex);
        free(cap->ring_buffer);
        cap->ring_buffer = NULL;
        return false;
    }

    cap->device_ready = true;
    return true;
}

static void mic_free(MicCapture* cap) {
    if (cap->device_ready) {
        cap->running = false;
        ma_device_stop(&cap->device);
        ma_device_uninit(&cap->device);
        ma_context_uninit(&cap->context);
        cap->device_ready = false;
    }
    free(cap->ring_buffer);
    cap->ring_buffer = NULL;
    pthread_mutex_destroy(&cap->mutex);
}

/* ============================================================
 * Execution modes
 * ============================================================ */

static int run_samples(QuranAsr* asr, const float* samples, size_t sample_count,
                       bool do_flush, bool do_bench, CliRunStats* st) {
    size_t pos = 0;
    while (pos < sample_count) {
        size_t n = sample_count - pos;
        if (n > FEED_CHUNK_SAMPLES) n = FEED_CHUNK_SAMPLES;
        int prev_steps = quran_asr_get_step_count(asr);
        if (quran_asr_process(asr, samples + pos, (int)n)) {
            record_step_timings(asr, st, prev_steps);
        }
        pos += n;
    }

    if (do_flush) {
        int prev_steps = quran_asr_get_step_count(asr);
        if (quran_asr_flush(asr)) {
            record_step_timings(asr, st, prev_steps);
        }
    }

    const char* err = quran_asr_last_error(asr);
    if (err[0]) {
        fprintf(stderr, "Engine error: %s\n", err);
        return 1;
    }

    printf("TRANSCRIPT: %s\n", quran_asr_get_transcript(asr));
    printf("Steps: %d\n", quran_asr_get_step_count(asr));
    print_track_summary(st);
    print_tutor_summary(asr, st);
    if (do_bench) {
        print_bench_summary(st, quran_asr_get_total_samples(asr));
    }
    return 0;
}

static int run_file_mode(const char* raw_path, QuranAsr* asr,
                         double offset_s, double duration_s,
                         bool do_flush, bool do_bench, CliRunStats* st) {
    FILE* f = fopen(raw_path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open raw file: %s\n", raw_path);
        return 1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        fprintf(stderr, "Failed to seek raw file: %s\n", raw_path);
        return 1;
    }
    long fsize = ftell(f);
    if (fsize <= 0 || (fsize % (long)sizeof(float)) != 0) {
        fclose(f);
        fprintf(stderr, "Invalid raw float32 file size (%ld bytes): %s\n", fsize, raw_path);
        return 1;
    }
    rewind(f);

    size_t sample_count = (size_t)fsize / sizeof(float);
    float* samples = (float*)malloc((size_t)fsize);
    if (!samples) {
        fclose(f);
        fprintf(stderr, "Out of memory reading %s\n", raw_path);
        return 1;
    }
    size_t got = fread(samples, sizeof(float), sample_count, f);
    fclose(f);
    if (got != sample_count) {
        fprintf(stderr, "Short read: %zu of %zu samples\n", got, sample_count);
        free(samples);
        return 1;
    }

    size_t start_idx = (offset_s > 0.0) ? (size_t)(offset_s * 16000.0) : 0;
    if (start_idx >= sample_count) {
        fprintf(stderr, "Offset %.2fs exceeds audio length %.2fs\n",
                offset_s, (double)sample_count / 16000.0);
        free(samples);
        return 1;
    }
    size_t slice_len = sample_count - start_idx;
    if (duration_s > 0.0) {
        size_t req_len = (size_t)(duration_s * 16000.0);
        if (req_len < slice_len) slice_len = req_len;
    }

    if (!st->quiet) {
        printf("File mode: %zu samples (%.2f s @16kHz)\n",
               slice_len, (double)slice_len / 16000.0);
    }

    int rc = run_samples(asr, samples + start_idx, slice_len, do_flush, do_bench, st);
    free(samples);
    return rc;
}

static int run_wav_mode(const char* wav_path, QuranAsr* asr,
                        double offset_s, double duration_s,
                        bool do_flush, bool do_bench, CliRunStats* st) {
    WavAudio wav;
    if (!wav_io_load(wav_path, &wav)) {
        return 1;
    }

    size_t start_idx = (offset_s > 0.0) ? (size_t)(offset_s * 16000.0) : 0;
    if (start_idx >= wav.count) {
        fprintf(stderr, "Offset %.2fs exceeds audio length %.2fs\n",
                offset_s, (double)wav.count / 16000.0);
        wav_io_free(&wav);
        return 1;
    }
    size_t slice_len = wav.count - start_idx;
    if (duration_s > 0.0) {
        size_t req_len = (size_t)(duration_s * 16000.0);
        if (req_len < slice_len) slice_len = req_len;
    }

    if (!st->quiet) {
        printf("WAV mode: %s (%zu samples, %.2f s @16kHz)\n",
               wav_path, slice_len, (double)slice_len / 16000.0);
    }
    int rc = run_samples(asr, wav.samples + start_idx, slice_len, do_flush, do_bench, st);
    wav_io_free(&wav);
    return rc;
}

static int run_mic_mode(QuranAsr* asr, bool do_bench, CliRunStats* st) {
    MicCapture cap;
    if (!mic_init(&cap)) {
        fprintf(stderr, "Failed to initialize microphone capture device\n");
        return 1;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    st->print_live = true;
    quran_asr_set_partial_cb(asr, on_partial, st);

    if (ma_device_start(&cap.device) != MA_SUCCESS) {
        fprintf(stderr, "Failed to start capture device\n");
        mic_free(&cap);
        return 1;
    }
    cap.running = true;

    if (!st->quiet) {
        fprintf(stderr, "Listening (16 kHz mono)... press Ctrl+C to stop.\n");
    }

    float chunk[FEED_CHUNK_SAMPLES];
    while (!g_stop_requested) {
        size_t got = mic_pop(&cap, chunk, FEED_CHUNK_SAMPLES);
        if (got > 0) {
            int prev_steps = quran_asr_get_step_count(asr);
            if (quran_asr_process(asr, chunk, (int)got)) {
                record_step_timings(asr, st, prev_steps);
            }
        } else {
            struct timespec req = {0, 10000000L}; /* 10 ms */
            nanosleep(&req, NULL);
        }
    }

    cap.running = false;
    ma_device_stop(&cap.device);

    for (;;) {
        size_t got = mic_pop(&cap, chunk, FEED_CHUNK_SAMPLES);
        if (got == 0) break;
        int prev_steps = quran_asr_get_step_count(asr);
        if (quran_asr_process(asr, chunk, (int)got)) {
            record_step_timings(asr, st, prev_steps);
        }
    }

    int prev_steps = quran_asr_get_step_count(asr);
    if (quran_asr_flush(asr)) {
        record_step_timings(asr, st, prev_steps);
    }

    if (st->print_live && !st->quiet) {
        printf("\n");
    }
    printf("TRANSCRIPT: %s\n", quran_asr_get_transcript(asr));
    printf("Steps: %d\n", quran_asr_get_step_count(asr));
    print_track_summary(st);
    print_tutor_summary(asr, st);

    unsigned overflows = 0;
    size_t dropped = 0;
    mic_stats(&cap, &overflows, &dropped);
    if (overflows > 0) {
        fprintf(stderr, "Warning: %u capture overflows (%zu samples dropped)\n",
                overflows, dropped);
    }
    if (do_bench) {
        print_bench_summary(st, quran_asr_get_total_samples(asr));
    }

    mic_free(&cap);
    return 0;
}

static void usage(const char* argv0) {
    fprintf(stderr,
        "Quran ASR v%s (headless CPU engine + Shazam verse tracker)\n"
        "usage:\n"
        "  %s --file <file.raw> [options]   stream raw float32 16kHz mono\n"
        "  %s --wav <audio>     [options]   decode WAV/FLAC/MP3/OGG and stream\n"
        "  %s --mic             [options]   live microphone capture\n"
        "\noptions:\n"
        "  --model <path>       ONNX model path\n"
        "  --tokens <path>      tokens.txt path\n"
        "  --track              enable 6,236-ayah Shazam verse tracking\n"
        "  --tutor <S:A[-B]>    evaluate recitation against canonical passage\n"
        "  --tutor-auto         evaluate against Shazam-tracked surah:1..ayah\n"
        "  --tutor-json         also emit TUTOR_JSON report line\n"
        "  --index <path>       binary index path (default: data/quran_index.bin)\n"
        "  --offset-s <sec>     skip initial seconds of audio input\n"
        "  --duration-s <sec>   process at most N seconds of audio input\n"
        "  --threads <N>        ONNX Runtime intra-op threads (default: 1)\n"
        "  --flush              flush trailing partial window in --file mode\n"
        "  --bench              print per-step fbank & inference timing stats\n"
        "  --quiet              suppress banner/progress lines\n"
        "  -h, --help           show this help\n",
        quran_asr_version(), argv0, argv0, argv0);
}

int main(int argc, char** argv) {
    const char* env_model = getenv("QURAN_ASR_MODEL");
    const char* env_tokens = getenv("QURAN_ASR_TOKENS");
    const char* env_index = getenv("QURAN_ASR_INDEX");
    const char* model_path = (env_model && *env_model) ? env_model : DEFAULT_MODEL_PATH;
    const char* tokens_path = (env_tokens && *env_tokens) ? env_tokens : DEFAULT_TOKENS_PATH;
    const char* index_path = (env_index && *env_index) ? env_index : DEFAULT_INDEX_PATH;

    char model_buf[1024], tokens_buf[1024], index_buf[1024];
    model_path = resolve_asset_path(model_path, "models", model_buf, sizeof(model_buf));
    tokens_path = resolve_asset_path(tokens_path, "models", tokens_buf, sizeof(tokens_buf));
    index_path = resolve_asset_path(index_path, "data", index_buf, sizeof(index_buf));

    const char* raw_path = NULL;
    const char* wav_path = NULL;
    bool mic_mode = false;
    bool track_mode = false;
    bool tutor_mode = false;
    bool tutor_auto = false;
    bool tutor_json = false;
    int tutor_surah = 0, tutor_ayah0 = 0, tutor_ayah1 = 0;
    bool flush_set = false;
    bool do_flush = false;
    bool do_bench = false;
    bool quiet = false;
    int threads = 1;
    double offset_s = 0.0;
    double duration_s = 0.0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            raw_path = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if (strcmp(argv[i], "--mic") == 0) {
            mic_mode = true;
        } else if (strcmp(argv[i], "--track") == 0) {
            track_mode = true;
        } else if (strcmp(argv[i], "--tutor") == 0 && i + 1 < argc) {
            const char* spec = argv[++i];
            int s = 0, a0 = 0, a1 = 0;
            if (sscanf(spec, "%d:%d-%d", &s, &a0, &a1) == 3) {
                tutor_surah = s; tutor_ayah0 = a0; tutor_ayah1 = a1;
            } else if (sscanf(spec, "%d:%d", &s, &a0) == 2) {
                tutor_surah = s; tutor_ayah0 = a0; tutor_ayah1 = a0;
            } else {
                fprintf(stderr, "Invalid --tutor range '%s' (expected S:A or S:A-B)\n", spec);
                return 2;
            }
            tutor_mode = true;
        } else if (strcmp(argv[i], "--tutor-auto") == 0) {
            tutor_mode = true;
            tutor_auto = true;
            track_mode = true;
        } else if (strcmp(argv[i], "--tutor-json") == 0) {
            tutor_json = true;
        } else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) {
            index_path = argv[++i];
        } else if (strcmp(argv[i], "--offset-s") == 0 && i + 1 < argc) {
            offset_s = atof(argv[++i]);
        } else if (strcmp(argv[i], "--duration-s") == 0 && i + 1 < argc) {
            duration_s = atof(argv[++i]);
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens_path = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
            if (threads < 1) threads = 1;
        } else if (strcmp(argv[i], "--flush") == 0) {
            flush_set = true;
            do_flush = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    int mode_count = (raw_path != NULL) + (wav_path != NULL) + (mic_mode ? 1 : 0);
    if (mode_count != 1) {
        usage(argv[0]);
        return 2;
    }

    if (wav_path && !flush_set) {
        do_flush = true;
    }

    QuranTracker* tracker = NULL;
    if (track_mode || tutor_mode) {
        tracker = quran_tracker_load(index_path);
        if (!tracker) {
            fprintf(stderr, "Failed to load Qur'an index: %s\n", index_path);
            return 1;
        }
    }

    QuranAsrConfig cfg = {
        .model_path = model_path,
        .tokens_path = tokens_path,
        .intra_op_threads = threads,
        .inter_op_threads = 1,
    };

    QuranAsr* asr = quran_asr_init_ex(&cfg);
    if (!asr) {
        fprintf(stderr, "Failed to initialize ASR engine: %s\n", quran_asr_last_error(NULL));
        quran_tracker_free(tracker);
        return 1;
    }

    CliRunStats st;
    memset(&st, 0, sizeof(st));
    st.quiet = quiet;
    st.tracker = tracker;
    st.track_mode = track_mode;
    st.tutor_mode = tutor_mode;
    st.tutor_auto = tutor_auto;
    st.tutor_json = tutor_json;
    st.tutor_surah = tutor_surah;
    st.tutor_ayah0 = tutor_ayah0;
    st.tutor_ayah1 = tutor_ayah1;

    int rc;
    if (raw_path) {
        rc = run_file_mode(raw_path, asr, offset_s, duration_s, do_flush, do_bench, &st);
    } else if (wav_path) {
        rc = run_wav_mode(wav_path, asr, offset_s, duration_s, do_flush, do_bench, &st);
    } else {
        rc = run_mic_mode(asr, do_bench, &st);
    }

    quran_tracker_free(tracker);
    quran_asr_free(asr);
    return rc;
}
