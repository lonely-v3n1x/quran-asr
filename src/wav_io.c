/*
 * WAV loading for the Quran ASR desktop app.
 *
 * Decodes any file miniaudio can read (WAV, FLAC, MP3, OGG, ...) and converts
 * it to the exact format the engine wants: 16 kHz, mono, float32.
 * ma_decoder performs the channel mixing and resampling, so the caller never
 * has to care about the file's native sample rate or channel layout.
 *
 * MINIAUDIO_IMPLEMENTATION must be defined in exactly one translation unit
 * (main.c provides it); this file only uses the declarations.
 */

#include "wav_io.h"

#include <miniaudio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WAV_IO_CHUNK_FRAMES 4096

bool wav_io_load(const char* path, WavAudio* out) {
    if (!out) return false;
    out->samples = NULL;
    out->count = 0;
    out->sample_rate = 0;
    out->channels = 0;
    if (!path || !*path) return false;

    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, 16000);
    ma_decoder decoder;
    if (ma_decoder_init_file(path, &cfg, &decoder) != MA_SUCCESS) {
        fprintf(stderr, "wav_io: cannot open '%s'\n", path);
        return false;
    }

    size_t cap = 16000 * 4; /* 4 s to start with, doubled as needed */
    float* samples = (float*)malloc(cap * sizeof(float));
    if (!samples) {
        ma_decoder_uninit(&decoder);
        return false;
    }

    size_t count = 0;
    float scratch[WAV_IO_CHUNK_FRAMES];

    for (;;) {
        ma_uint64 frames_read = 0;
        ma_result r = ma_decoder_read_pcm_frames(&decoder, scratch,
                                                 WAV_IO_CHUNK_FRAMES, &frames_read);
        if (frames_read > 0) {
            if (count + (size_t)frames_read > cap) {
                size_t new_cap = cap;
                while (count + (size_t)frames_read > new_cap) new_cap *= 2;
                float* grown = (float*)realloc(samples, new_cap * sizeof(float));
                if (!grown) {
                    free(samples);
                    ma_decoder_uninit(&decoder);
                    return false;
                }
                samples = grown;
                cap = new_cap;
            }
            /* mono output: one frame == one sample */
            memcpy(samples + count, scratch, (size_t)frames_read * sizeof(float));
            count += (size_t)frames_read;
        }
        if (r != MA_SUCCESS || frames_read == 0) break;
    }

    ma_decoder_uninit(&decoder);

    if (count == 0) {
        fprintf(stderr, "wav_io: '%s' decoded to zero samples\n", path);
        free(samples);
        return false;
    }

    out->samples = samples;
    out->count = count;
    out->sample_rate = 16000;
    out->channels = 1;
    return true;
}

void wav_io_free(WavAudio* audio) {
    if (!audio) return;
    free(audio->samples);
    audio->samples = NULL;
    audio->count = 0;
    audio->sample_rate = 0;
    audio->channels = 0;
}
