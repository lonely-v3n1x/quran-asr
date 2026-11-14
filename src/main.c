/*
 * Quran ASR - Live Transcription App
 *
 * CUI frontend with miniaudio capture, WAV file playback and ONNX Runtime
 * inference. Three input paths share one engine and one transcript panel:
 *
 *   live capture  - microphone -> 2 s ring buffer -> engine
 *   file playback - .wav via miniaudio decoder -> engine (progressive)
 *   --file <raw>  - headless float32 raw, for cross-validation only
 *
 * Audio is never discarded: every frame drains the whole ring buffer, an
 * overflow drops whole 100 ms chunks and is reported, and stopping an input
 * flushes the final partial window so the last words are transcribed.
 */

#include "quran_asr.h"
#include "fbank.h"
#include "wav_io.h"
#include <cui/cui.h>
#include <cui/cui_app.h>
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <math.h>

/* Samples per quran_asr_process call: 100 ms. */
#define FEED_CHUNK_SAMPLES 1600
/* Compiled fallback model/token paths; env QURAN_ASR_MODEL / QURAN_ASR_TOKENS
 * override these, and ./models/ is tried next so the binary runs from any cwd. */
#define DEFAULT_MODEL_PATH   "models/zipformer_p_arabic_v3.1.int8.onnx"
#define DEFAULT_TOKENS_PATH  "models/tokens.txt"
/* Ring-buffer drops happen in whole chunks so the timeline stays aligned. */
#define RING_DROP_GRANULE  FEED_CHUNK_SAMPLES
/* Upper bound on chunks drained per UI frame (guards against a runaway loop). */
#define MAX_CHUNKS_PER_FRAME 256

/* Arabic-script font used as a fallback for the embedded Latin fonts.
 * CUI's embedded Inter/Geist/Lucide have no Arabic glyphs, so without this the
 * transcript renders as missing-glyph boxes. */
static const char* const ARABIC_FONT_CANDIDATES[] = {
    "/usr/share/fonts/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/noto/NotoKufiArabic-Regular.ttf",
};

typedef enum AppMode {
    MODE_IDLE = 0,
    MODE_LIVE,       /* microphone capture */
    MODE_FILE        /* playing a decoded WAV through the engine */
} AppMode;

/* Audio capture state */
typedef struct {
    ma_context context;
    ma_device device;
    ma_device_config device_config;
    float* ring_buffer;
    size_t ring_capacity;
    size_t ring_write_pos;
    size_t ring_read_pos;
    pthread_mutex_t mutex;
    bool running;
    bool device_ready;
    QuranAsr* asr;
    /* For audio level visualization */
    float audio_level;
    /* Overflow accounting: audio dropped because the consumer fell behind. */
    unsigned overflows;
    size_t dropped_samples;
} AudioCapture;

/* App state */
typedef struct {
    cui_app* app;
    AudioCapture audio;
    QuranAsr* asr;

    /* UI state */
    AppMode mode;
    char transcript[8192];
    char partial_text[4096];
    float confidence;
    double last_inference_ms;
    int total_steps;

    /* Visualization */
    float audio_history[256];
    int audio_history_pos;

    /* Timing */
    double frame_time;
    int frame_count;

    /* Arabic font registration (deferred until the cui_ctx exists) */
    bool fonts_ready;
    bool arabic_font_loaded;

    /* File playback */
    WavAudio wav;
    size_t wav_pos;
    char wav_path[512];

    /* Tail flush: last sample fed, used to pad the final partial window */
    float last_sample;
    bool have_last_sample;

    /* One-line user feedback (errors, load results) */
    char notice[256];
} AppState;

/* Forward declarations */
static void audio_callback(ma_device* pDevice, void* pOutput, const void* pInput, ma_uint32 frameCount);
static void partial_callback(const char* text, float conf, void* user_data);
static void final_callback(const char* text, void* user_data);
static void app_frame(cui_ctx* ui, void* user);
static bool init_audio(AudioCapture* cap, AppState* state);
static void cleanup_audio(AudioCapture* cap);
static void push_audio(AudioCapture* cap, const float* samples, size_t count);
static size_t pop_audio(AudioCapture* cap, float* out, size_t max_count);
static void feed_engine(AppState* state, const float* samples, size_t count);
static void flush_tail(AppState* state);
static bool start_file_playback(AppState* state, const char* path);
static void stop_input(AppState* state);
static void clear_transcript(AppState* state);

/* ============================================================
 * Audio Capture
 * ============================================================ */

static void audio_callback(ma_device* pDevice, void* pOutput, const void* pInput, ma_uint32 frameCount) {
    AudioCapture* cap = (AudioCapture*)pDevice->pUserData;
    if (!cap || !cap->running || !pInput) return;

    const float* input = (const float*)pInput;
    size_t count = frameCount * pDevice->capture.channels;
    push_audio(cap, input, count);
}

static bool init_audio(AudioCapture* cap, AppState* state) {
    ma_result result;

    memset(cap, 0, sizeof(*cap));
    cap->asr = state->asr;
    cap->ring_capacity = 16000 * 2; /* 2 seconds at 16kHz mono */
    cap->ring_buffer = (float*)malloc(cap->ring_capacity * sizeof(float));
    if (!cap->ring_buffer) {
        fprintf(stderr, "Failed to allocate audio ring buffer\n");
        return false;
    }
    pthread_mutex_init(&cap->mutex, NULL);

    /* Context */
    result = ma_context_init(NULL, 0, NULL, &cap->context);
    if (result != MA_SUCCESS) {
        fprintf(stderr, "Failed to init miniaudio context: %d\n", result);
        pthread_mutex_destroy(&cap->mutex);
        free(cap->ring_buffer);
        cap->ring_buffer = NULL;
        return false;
    }

    /* Device config: 16kHz mono float32 */
    cap->device_config = ma_device_config_init(ma_device_type_capture);
    cap->device_config.capture.format = ma_format_f32;
    cap->device_config.capture.channels = 1;
    cap->device_config.sampleRate = 16000;
    cap->device_config.dataCallback = audio_callback;
    cap->device_config.pUserData = cap;

    result = ma_device_init(&cap->context, &cap->device_config, &cap->device);
    if (result != MA_SUCCESS) {
        fprintf(stderr, "Failed to init capture device: %d\n", result);
        ma_context_uninit(&cap->context);
        pthread_mutex_destroy(&cap->mutex);
        free(cap->ring_buffer);
        cap->ring_buffer = NULL;
        return false;
    }

    /* Capture stays stopped until the user presses Start Recording. */
    cap->device_ready = true;
    cap->running = false;

    printf("Audio capture ready: 16kHz mono float32\n");
    return true;
}

static void cleanup_audio(AudioCapture* cap) {
    if (cap->device_ready) {
        cap->running = false;
        ma_device_stop(&cap->device);
        ma_device_uninit(&cap->device);
        ma_context_uninit(&cap->context);
        cap->device_ready = false;
    }
    if (cap->ring_buffer) {
        free(cap->ring_buffer);
        cap->ring_buffer = NULL;
    }
    pthread_mutex_destroy(&cap->mutex);
}

/* Push captured audio into the ring buffer.
 *
 * When the consumer falls behind, the oldest audio is dropped in whole
 * RING_DROP_GRANULE chunks (never a partial chunk, so the sample timeline keeps
 * its alignment) and the loss is counted instead of silently corrupting the
 * stream by overwriting the newest samples. */
static void push_audio(AudioCapture* cap, const float* samples, size_t count) {
    if (!cap || !cap->ring_buffer || !samples || count == 0) return;

    /* A single block larger than the ring can only keep its newest tail. */
    if (count > cap->ring_capacity) {
        size_t excess = count - cap->ring_capacity;
        samples += excess;
        count = cap->ring_capacity;
        cap->overflows++;
        cap->dropped_samples += excess;
    }

    pthread_mutex_lock(&cap->mutex);

    size_t used = (cap->ring_write_pos + cap->ring_capacity - cap->ring_read_pos)
                  % cap->ring_capacity;
    /* One slot is reserved so full and empty are distinguishable. */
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

    /* Track audio level for visualization: RMS of the incoming block */
    size_t n = count < 256 ? count : 256;
    float sum = 0;
    for (size_t j = 0; j < n; j++) sum += samples[j] * samples[j];
    cap->audio_level = sqrtf(sum / (float)n);

    pthread_mutex_unlock(&cap->mutex);
}

static size_t pop_audio(AudioCapture* cap, float* out, size_t max_count) {
    if (!cap || !cap->ring_buffer || max_count == 0) return 0;

    pthread_mutex_lock(&cap->mutex);

    size_t available = (cap->ring_write_pos + cap->ring_capacity - cap->ring_read_pos)
                       % cap->ring_capacity;
    size_t to_read = available < max_count ? available : max_count;

    for (size_t i = 0; i < to_read; i++) {
        out[i] = cap->ring_buffer[cap->ring_read_pos];
        cap->ring_read_pos = (cap->ring_read_pos + 1) % cap->ring_capacity;
    }

    pthread_mutex_unlock(&cap->mutex);
    return to_read;
}

/* ============================================================
 * Engine feeding
 * ============================================================ */

/* Hand `count` samples to the engine and refresh the derived UI state. */
static void feed_engine(AppState* state, const float* samples, size_t count) {
    if (!state->asr || count == 0) return;

    quran_asr_process(state->asr, samples, (int)count);
    state->last_sample = samples[count - 1];
    state->have_last_sample = true;
    state->total_steps = quran_asr_get_step_count(state->asr);
}

/* Push the level of a block into the waveform history. */
static void push_level(AppState* state, float level) {
    state->audio_history[state->audio_history_pos] = level;
    state->audio_history_pos = (state->audio_history_pos + 1) % 256;
}

/* The engine only runs a step when a complete 10000-sample window is buffered,
 * so a recording always ends with up to 10000 samples that were never
 * transcribed. Pad the last window by repeating the final sample so the closing
 * words are decoded too. */
static void flush_tail(AppState* state) {
    if (!state->asr || !state->have_last_sample) return;

    /* At most two extra steps: one for the pending window, one to be safe. */
    for (int iter = 0; iter < 2; iter++) {
        int steps = quran_asr_get_step_count(state->asr);
        int have = quran_asr_get_audio_len(state->asr);
        int need = steps * T_ADVANCE * FBANK_FRAME_SHIFT + FBANK_CHUNK_SAMPLES;
        int pad = need - have;
        if (pad <= 0) break;
        if (pad > FBANK_CHUNK_SAMPLES) pad = FBANK_CHUNK_SAMPLES;

        float filler[FEED_CHUNK_SAMPLES];
        int remaining = pad;
        while (remaining > 0) {
            int n = remaining < FEED_CHUNK_SAMPLES ? remaining : FEED_CHUNK_SAMPLES;
            for (int i = 0; i < n; i++) filler[i] = state->last_sample;
            feed_engine(state, filler, (size_t)n);
            remaining -= n;
        }
    }

    /* Publish whatever the flush produced. */
    const char* text = quran_asr_get_transcript(state->asr);
    if (text && *text) partial_callback(text, 0.9f, state);
}

static void clear_transcript(AppState* state) {
    state->transcript[0] = '\0';
    state->partial_text[0] = '\0';
    state->total_steps = 0;
    state->last_inference_ms = 0;
    state->confidence = 0;
    state->have_last_sample = false;
    state->audio_history_pos = 0;
    state->audio_history[0] = 0;
}

static bool start_file_playback(AppState* state, const char* path) {
    if (!path || !*path) {
        snprintf(state->notice, sizeof(state->notice), "Enter a WAV path first");
        return false;
    }

    wav_io_free(&state->wav);
    if (!wav_io_load(path, &state->wav)) {
        snprintf(state->notice, sizeof(state->notice), "Could not open %.180s", path);
        state->mode = MODE_IDLE;
        return false;
    }

    quran_asr_reset(state->asr);
    clear_transcript(state);
    state->wav_pos = 0;
    state->mode = MODE_FILE;
    snprintf(state->notice, sizeof(state->notice), "Loaded %.1f s from %.160s",
             (double)state->wav.count / 16000.0, path);
    return true;
}

/* Stop whichever input is running, flushing its tail exactly once. */
static void stop_input(AppState* state) {
    if (state->mode == MODE_LIVE) {
        state->audio.running = false;
        if (state->audio.device_ready) ma_device_stop(&state->audio.device);
        flush_tail(state);
    } else if (state->mode == MODE_FILE) {
        /* Finish the file if the user stopped early, then flush. */
        while (state->wav_pos < state->wav.count) {
            size_t n = state->wav.count - state->wav_pos;
            if (n > FEED_CHUNK_SAMPLES) n = FEED_CHUNK_SAMPLES;
            feed_engine(state, state->wav.samples + state->wav_pos, n);
            state->wav_pos += n;
        }
        flush_tail(state);
    }
    state->mode = MODE_IDLE;
    state->audio.audio_level = 0;
}

/* ============================================================
 * ASR Callbacks
 * ============================================================ */

static void partial_callback(const char* text, float conf, void* user_data) {
    AppState* state = (AppState*)user_data;
    strncpy(state->partial_text, text, sizeof(state->partial_text) - 1);
    state->partial_text[sizeof(state->partial_text) - 1] = '\0';
    state->confidence = conf;
}

static void final_callback(const char* text, void* user_data) {
    AppState* state = (AppState*)user_data;
    size_t len = strlen(state->transcript);
    size_t text_len = strlen(text);

    if (len + text_len + 2 < sizeof(state->transcript)) {
        if (len > 0) {
            state->transcript[len++] = ' ';
        }
        memcpy(state->transcript + len, text, text_len);
        len += text_len;
        state->transcript[len] = '\0';
    }
    state->partial_text[0] = '\0';
}

/* ============================================================
 * Arabic font registration
 * ============================================================ */

/* cui_app_run() creates the cui_ctx, so the font can only be loaded once the
 * first frame runs. Registering an Arabic-script face as a fallback keeps the
 * embedded Latin fonts for UI chrome while the transcript gets real glyphs. */
static void ensure_arabic_font(cui_ctx* ui, AppState* state) {
    if (state->fonts_ready) return;
    state->fonts_ready = true;

    const size_t n = sizeof(ARABIC_FONT_CANDIDATES) / sizeof(ARABIC_FONT_CANDIDATES[0]);
    cui_font arabic = -1;
    for (size_t i = 0; i < n && arabic < 0; i++) {
        arabic = cui_font_load_file(ui, ARABIC_FONT_CANDIDATES[i]);
    }
    if (arabic < 0) {
        fprintf(stderr, "No Arabic font found; transcript will show missing glyphs\n");
        return;
    }

    /* BODY covers cui_text/cui_muted, MEDIUM the buttons and fields, DISPLAY the
     * headings. CUI_FONT_ICONS stays Latin-only. */
    cui_font_add_fallback(ui, CUI_FONT_BODY, arabic);
    cui_font_add_fallback(ui, CUI_FONT_MEDIUM, arabic);
    cui_font_add_fallback(ui, CUI_FONT_DISPLAY, arabic);
    state->arabic_font_loaded = true;
}

/* ============================================================
 * UI Rendering
 * ============================================================ */

static void render_audio_waveform(cui_ctx* ui, const AppState* state) {
    float h = 80;

    cui_box_begin(ui, &(cui_box){
        .width = CUI_FILL,
        .height = CUI_PX(h),
        .bg = CUI_COLOR_SURFACE_MUTED,
        .radius = 6,
    });

    cui_rect bounds = cui_last_rect(ui);

    /* Draw waveform */
    const float* history = state->audio_history;
    int count = 256;
    float center_y = bounds.y + bounds.h / 2;
    float scale = bounds.h / 2 * 0.8f;

    if (state->audio_history_pos > 0) {
        cui_vec2 prev = { bounds.x, center_y };
        bool first = true;

        for (int i = 0; i < count; i++) {
            int idx = (state->audio_history_pos + i) % count;
            float x = bounds.x + (float)i / count * bounds.w;
            float y = center_y - history[idx] * scale;

            cui_vec2 curr = { x, y };
            if (!first) {
                cui_draw_line(ui, prev, curr, 1.5f, CUI_COLOR_ACCENT);
            }
            prev = curr;
            first = false;
        }
    }

    /* Draw center line */
    cui_draw_line(ui,
        (cui_vec2){ bounds.x, center_y },
        (cui_vec2){ bounds.x + bounds.w, center_y },
        0.5f, CUI_COLOR_BORDER);

    cui_box_end(ui);
}

static void render_transcript(cui_ctx* ui, const AppState* state) {
    cui_box_begin(ui, &(cui_box){
        .width = CUI_FILL,
        .height = CUI_PX(200),
        .bg = CUI_COLOR_SURFACE,
        .border = 1,
        .border_color = CUI_COLOR_BORDER,
        .radius = 6,
        .pad = 12,
        .scroll_y = true,
    });

    /* Auto direction lets the shaper treat Arabic as RTL and mirror the
     * paragraph, while a Latin transcript still lays out left to right. */
    if (strlen(state->partial_text) > 0) {
        cui_text_ex(ui, state->partial_text, &(cui_text_opts){
            .size = 20,
            .color = CUI_COLOR_ACCENT,
            .line_height = 1.7f,
            .direction = CUI_DIRECTION_AUTO,
        });
        cui_spacer(ui);
    }

    if (strlen(state->transcript) > 0) {
        cui_text_ex(ui, state->transcript, &(cui_text_opts){
            .size = 17,
            .color = CUI_COLOR_FOREGROUND,
            .line_height = 1.7f,
            .direction = CUI_DIRECTION_AUTO,
        });
    }

    if (strlen(state->partial_text) == 0 && strlen(state->transcript) == 0) {
        cui_muted(ui, "Start Recording, or load a WAV file to transcribe.");
    }

    cui_box_end(ui);
}

static void render_status_bar(cui_ctx* ui, const AppState* state) {
    cui_row_begin(ui, &(cui_box){
        .width = CUI_FILL,
        .height = CUI_PX(36),
        .gap = 12,
        .pad_x = 12,
        .pad_y = 6,
        .align = CUI_ALIGN_CENTER,
    });

    /* Input mode indicator */
    if (state->mode == MODE_LIVE) {
        cui_badge_ex(ui, "RECORDING", &(cui_badge_opts){
            .tone = CUI_TONE_DANGER,
            .dot = true,
        });
    } else if (state->mode == MODE_FILE) {
        cui_badge_ex(ui, "PLAYING FILE", &(cui_badge_opts){
            .tone = CUI_TONE_INFO,
            .dot = true,
        });
    } else {
        cui_badge_ex(ui, "IDLE", &(cui_badge_opts){
            .tone = CUI_TONE_NEUTRAL,
            .dot = false,
        });
    }

    cui_spacer(ui);

    /* File progress */
    if (state->mode == MODE_FILE && state->wav.count > 0) {
        char buf[64];
        int pct = (int)(100.0 * (double)state->wav_pos / (double)state->wav.count);
        snprintf(buf, sizeof(buf), "File: %d%%", pct);
        cui_muted(ui, buf);
        cui_spacer(ui);
    }

    /* Inference time */
    if (state->last_inference_ms > 0) {
        char buf[64];
        snprintf(buf, sizeof(buf), "Step: %.1f ms", state->last_inference_ms);
        cui_muted(ui, buf);
        cui_spacer(ui);
    }

    /* Steps */
    char steps_buf[32];
    snprintf(steps_buf, sizeof(steps_buf), "Steps: %d", state->total_steps);
    cui_muted(ui, steps_buf);
    cui_spacer(ui);

    /* Dropped audio, only when something was actually lost. */
    if (state->audio.overflows > 0) {
        char buf[96];
        snprintf(buf, sizeof(buf), "Dropped %.1f s",
                 (double)state->audio.dropped_samples / 16000.0);
        cui_muted(ui, buf);
        cui_spacer(ui);
    }

    /* Model info */
    cui_muted(ui, "zipformer_p_arabic_v3.1.int8.onnx | 61-frame chunks, 48-frame advance");

    cui_box_end(ui);
}

/* Feed the active input. Called every frame before drawing. */
static void pump_input(cui_ctx* ui, AppState* state) {
    if (state->mode == MODE_LIVE) {
        float chunk[FEED_CHUNK_SAMPLES];
        /* Drain everything the capture thread produced: never drop a short
         * read, and never let a backlog build up across frames. */
        for (int guard = 0; guard < MAX_CHUNKS_PER_FRAME; guard++) {
            size_t got = pop_audio(&state->audio, chunk, FEED_CHUNK_SAMPLES);
            if (got == 0) break;

            double t0 = cui_time(ui);
            feed_engine(state, chunk, got);
            double dt = (cui_time(ui) - t0) * 1000.0;
            if (dt > state->last_inference_ms) state->last_inference_ms = dt;

            if (state->audio.audio_level > 0) push_level(state, state->audio.audio_level);
        }

        const char* text = quran_asr_get_transcript(state->asr);
        if (text && *text) partial_callback(text, 0.9f, state);
    } else if (state->mode == MODE_FILE) {
        /* Advance the file in 100 ms chunks, paced by a small time budget so the
         * transcript fills in progressively instead of freezing the window. */
        double t0 = cui_time(ui);
        int fed_any = 0;
        while (state->wav_pos < state->wav.count) {
            if (fed_any && (cui_time(ui) - t0) > 0.012) break;

            size_t n = state->wav.count - state->wav_pos;
            if (n > FEED_CHUNK_SAMPLES) n = FEED_CHUNK_SAMPLES;

            float sum = 0;
            for (size_t i = 0; i < n; i++) sum += state->wav.samples[state->wav_pos + i] *
                                                  state->wav.samples[state->wav_pos + i];
            push_level(state, sqrtf(sum / (float)n));

            double s0 = cui_time(ui);
            feed_engine(state, state->wav.samples + state->wav_pos, n);
            double dt = (cui_time(ui) - s0) * 1000.0;
            if (dt > state->last_inference_ms) state->last_inference_ms = dt;

            state->wav_pos += n;
            fed_any = 1;
        }

        if (state->wav_pos >= state->wav.count) {
            flush_tail(state);
            state->mode = MODE_IDLE;
            snprintf(state->notice, sizeof(state->notice),
                     "Finished: %d steps, %.1f s audio",
                     state->total_steps, (double)state->wav.count / 16000.0);
        }

        const char* text = quran_asr_get_transcript(state->asr);
        if (text && *text) partial_callback(text, 0.9f, state);
    }
}

static void render_controls(cui_ctx* ui, AppState* state) {
    bool busy = (state->mode != MODE_IDLE);

    cui_row_begin(ui, &(cui_box){
        .width = CUI_FILL,
        .height = CUI_PX(44),
        .gap = 10,
        .align = CUI_ALIGN_CENTER,
    });

    cui_input_ex(ui, "wav_path", state->wav_path, sizeof(state->wav_path),
        &(cui_input_opts){
            .placeholder = "path/to/recitation.wav",
            .size = CUI_SIZE_MD,
            .width = CUI_FILL,
            .clearable = true,
            .disabled = busy,
        });

    cui_box_end(ui);

    cui_row_begin(ui, &(cui_box){
        .width = CUI_FILL,
        .height = CUI_PX(48),
        .gap = 12,
        .justify = CUI_JUSTIFY_CENTER,
        .align = CUI_ALIGN_CENTER,
    });

    if (!busy) {
        if (cui_button_ex(ui, "Start Recording", &(cui_button_opts){
            .variant = CUI_BUTTON_DEFAULT,
            .size = CUI_SIZE_MD,
            .width = CUI_PX(160),
        })) {
            quran_asr_reset(state->asr);
            clear_transcript(state);
            state->notice[0] = '\0';
            if (state->audio.device_ready) {
                ma_device_start(&state->audio.device);
                state->audio.running = true;
                state->mode = MODE_LIVE;
            } else {
                snprintf(state->notice, sizeof(state->notice),
                         "No audio capture device available");
            }
        }

        if (cui_button_ex(ui, "Load WAV", &(cui_button_opts){
            .variant = CUI_BUTTON_SECONDARY,
            .size = CUI_SIZE_MD,
            .width = CUI_PX(140),
        })) {
            start_file_playback(state, state->wav_path);
        }
    } else {
        if (cui_button_ex(ui, "Stop", &(cui_button_opts){
            .variant = CUI_BUTTON_DEFAULT,
            .size = CUI_SIZE_MD,
            .width = CUI_PX(120),
        })) {
            stop_input(state);
        }
    }

    if (cui_button_ex(ui, "Clear", &(cui_button_opts){
        .variant = CUI_BUTTON_GHOST,
        .size = CUI_SIZE_MD,
        .width = CUI_PX(90),
    })) {
        clear_transcript(state);
        quran_asr_reset(state->asr);
        state->notice[0] = '\0';
    }

    cui_box_end(ui);
}

static void app_frame(cui_ctx* ui, void* user) {
    AppState* state = (AppState*)user;

    ensure_arabic_font(ui, state);
    pump_input(ui, state);

    /* Build UI */
    cui_column_begin(ui, &(cui_box){
        .width = CUI_FILL,
        .height = CUI_FILL,
        .pad = 16,
        .gap = 12,
    });

    /* Header */
    cui_heading(ui, "Quran ASR - Live Transcription", 2);
    cui_muted(ui, "Al-Afasy Murattal \u2022 Streaming zipformer2 CTC \u2022 16kHz mono");

    /* Waveform */
    render_audio_waveform(ui, state);

    /* Transcript area */
    render_transcript(ui, state);

    /* Status bar */
    render_status_bar(ui, state);

    /* Controls */
    render_controls(ui, state);

    /* Feedback line */
    if (state->notice[0]) {
        cui_muted(ui, state->notice);
    }

    cui_box_end(ui);
}

/* ============================================================
 * Main
 * ============================================================ */

/* Headless mode: reads raw float32 16kHz mono, processes through ASR,
 * prints transcript + per-step timing. Used for cross-validation against
 * decode_ref.py. Output here is a known-good reference and must not change. */
static int run_file_mode(const char* raw_path, const char* model_path, const char* tokens_path) {
    FILE* f = fopen(raw_path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open raw file: %s\n", raw_path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    int sample_count = (int)(fsize / sizeof(float));
    float* samples = (float*)malloc(fsize);
    if (!samples) { fclose(f); return 1; }
    size_t got = fread(samples, sizeof(float), sample_count, f);
    fclose(f);
    if ((int)got != sample_count) {
        fprintf(stderr, "Short read: %zu of %d samples\n", got, sample_count);
        free(samples);
        return 1;
    }
    printf("File mode: %d samples (%.2f s @16kHz)\n", sample_count, sample_count / 16000.0);

    QuranAsr* asr = quran_asr_init(model_path, tokens_path);
    if (!asr) {
        fprintf(stderr, "Failed to initialize ASR engine\n");
        free(samples);
        return 1;
    }

    /* Process in small chunks (simulate streaming), quran_asr_process buffers
     * internally until a full step is ready. */
    int chunk_size = 1600;  /* 100 ms */
    int pos = 0;

    while (pos < sample_count) {
        int n = sample_count - pos;
        if (n > chunk_size) n = chunk_size;
        quran_asr_process(asr, samples + pos, n);
        pos += n;
    }

    const char* transcript = quran_asr_get_transcript(asr);
    int steps = quran_asr_get_step_count(asr);
    printf("TRANSCRIPT: %s\n", transcript);
    printf("Steps: %d\n", steps);

    quran_asr_free(asr);
    free(samples);
    return 0;
}

static void usage(const char* argv0) {
    fprintf(stderr,
        "usage:\n"
        "  %s [--model M] [--tokens T]            launch the GUI\n"
        "  %s --wav <file.wav> [--model M]        launch the GUI with a file loaded\n"
        "  %s --file <file.raw> [--model M]       headless float32 validation run\n",
        argv0, argv0, argv0);
}

/* Resolve a model/token path: accept as-is if it exists, otherwise try
 * ./models/ and then /home/ysre/Downloads/ so the binary runs from any cwd.
 * Writes into `out` and returns it; callers pass distinct buffers so the
 * model and token paths cannot clobber each other. */
static const char* resolve_model_path(const char* candidate, char* out, size_t out_size) {
    if (candidate && *candidate) {
        FILE* f = fopen(candidate, "rb");
        if (f) { fclose(f); return candidate; }
    }
    if (candidate && *candidate) {
        /* Try the bare filename in models/ and Downloads/, so a default like
         * "models/x.onnx" does not become "models/models/x.onnx". */
        const char* base = strrchr(candidate, '/');
        base = base ? base + 1 : candidate;
        snprintf(out, out_size, "models/%s", base);
        FILE* f = fopen(out, "rb");
        if (f) { fclose(f); return out; }
        snprintf(out, out_size, "/home/ysre/Downloads/%s", base);
        f = fopen(out, "rb");
        if (f) { fclose(f); return out; }
    }
    return candidate;
}

int main(int argc, char** argv) {
    /* Defaults: env var first, then compiled fallback, then ./models/ */
    const char* model_path = getenv("QURAN_ASR_MODEL");
    const char* tokens_path = getenv("QURAN_ASR_TOKENS");
    const char* wav_path = NULL;
    const char* raw_path = NULL;

    if (!model_path) model_path = DEFAULT_MODEL_PATH;
    if (!tokens_path) tokens_path = DEFAULT_TOKENS_PATH;

    char model_buf[1024], tokens_buf[1024];
    model_path = resolve_model_path(model_path, model_buf, sizeof(model_buf));
    tokens_path = resolve_model_path(tokens_path, tokens_buf, sizeof(tokens_buf));

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            raw_path = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    /* --file <raw> : headless file-based validation */
    if (raw_path) {
        return run_file_mode(raw_path, model_path, tokens_path);
    }

    /* Initialize ASR engine */
    printf("Initializing Quran ASR engine...\n");
    printf("  Model: %s\n", model_path);
    printf("  Tokens: %s\n", tokens_path);

    QuranAsr* asr = quran_asr_init(model_path, tokens_path);
    if (!asr) {
        fprintf(stderr, "Failed to initialize ASR engine\n");
        return 1;
    }

    /* Set callbacks */
    static AppState state;
    memset(&state, 0, sizeof(state));
    state.asr = asr;
    state.mode = MODE_IDLE;
    quran_asr_set_partial_cb(asr, partial_callback, &state);
    quran_asr_set_final_cb(asr, final_callback, &state);

    /* Default WAV path for the Load button */
    snprintf(state.wav_path, sizeof(state.wav_path), "%s", "phase1/fatiha8s.wav");

    /* Initialize audio. A missing capture device must not stop file playback. */
    if (!init_audio(&state.audio, &state)) {
        fprintf(stderr, "Audio capture unavailable; file mode only\n");
        snprintf(state.notice, sizeof(state.notice),
                 "No microphone available - use Load WAV for file transcription");
    }

    /* Preload a file when asked; playback starts on the first frame. */
    if (wav_path) {
        snprintf(state.wav_path, sizeof(state.wav_path), "%s", wav_path);
        if (!wav_io_load(wav_path, &state.wav)) {
            snprintf(state.notice, sizeof(state.notice), "Could not open %.180s", wav_path);
        } else {
            state.mode = MODE_FILE;
            state.wav_pos = 0;
            quran_asr_reset(asr);
            clear_transcript(&state);
            printf("Loaded %s: %zu samples (%.2f s)\n",
                   wav_path, state.wav.count, (double)state.wav.count / 16000.0);
        }
    }

    /* Run main loop */
    cui_app_run(&(cui_app_desc){
        .title = "Quran ASR - Live Transcription",
        .width = 900,
        .height = 700,
        .theme = CUI_THEME_DARK,
        .accent = CUI_ACCENT_GREEN,
        .app_id = "org.quran.asr"
    }, app_frame, &state);

    /* Cleanup */
    cleanup_audio(&state.audio);
    wav_io_free(&state.wav);
    quran_asr_free(asr);

    return 0;
}
