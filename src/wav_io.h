/*
 * WAV loading for the Quran ASR desktop app.
 * Decodes to 16 kHz mono float32 using miniaudio's ma_decoder.
 */

#ifndef WAV_IO_H
#define WAV_IO_H

#include <stdbool.h>
#include <stddef.h>

typedef struct WavAudio {
    float* samples;   /* always 16 kHz mono float32 */
    size_t count;     /* number of samples */
    int sample_rate;  /* 16000 on success */
    int channels;     /* 1 on success */
} WavAudio;

/* Decode `path` to 16 kHz mono float32. Returns false on failure. */
bool wav_io_load(const char* path, WavAudio* out);

/* Release the buffer and zero the struct. */
void wav_io_free(WavAudio* audio);

#endif /* WAV_IO_H */
