# Quran ASR — reusable C library

Streaming CTC decoder for Arabic Qur'an recitation, powered by ONNX Runtime.
The library compiles to `libquran_asr.a` and `libquran_asr.so`; `main.c` is the
headless CLI frontend (`--file`, `--wav`, `--mic`).

## Public API (`quran_asr.h`, v0.2.0)

```c
#include "quran_asr.h"

QuranAsr* quran_asr_init(const char* model_path, const char* tokens_path);
QuranAsr* quran_asr_init_ex(const QuranAsrConfig* cfg);
void      quran_asr_free(QuranAsr* asr);

/* Feed 16 kHz mono float32 in any chunk size; runs all completed steps. */
bool quran_asr_process(QuranAsr* asr, const float* samples, int count);

/* Flush trailing partial audio (< 10 000 samples) at end-of-stream and fire final_cb. */
bool quran_asr_flush(QuranAsr* asr);

void quran_asr_set_partial_cb(QuranAsr* asr, QuranAsrPartialCb cb, void* user_data);
void quran_asr_set_final_cb(QuranAsr* asr, QuranAsrFinalCb cb, void* user_data);

void        quran_asr_reset(QuranAsr* asr);
const char* quran_asr_get_transcript(const QuranAsr* asr);
int         quran_asr_get_step_count(const QuranAsr* asr);
int         quran_asr_get_audio_len(const QuranAsr* asr);
int64_t     quran_asr_get_total_samples(const QuranAsr* asr);
double      quran_asr_get_last_fbank_ms(const QuranAsr* asr);
double      quran_asr_get_last_inference_ms(const QuranAsr* asr);

/* Pass NULL to read the last initialization failure message. */
const char* quran_asr_last_error(const QuranAsr* asr);
const char* quran_asr_version(void);
```

## Engine & DSP architecture

- **Filterbank (`fbank.c` + `fbank_avx2.S`)**:
  - 512-point real FFT computed via a 256-point double-precision complex FFT +
    real-FFT unpack (`2×` less FFT work).
  - Precomputed twiddles, Povey window, bit-reversal permutation, and sparse
    4-aligned mel filterbank weights (~24 KB total state).
  - Runtime CPUID dispatch selects x86-64 AVX2/FMA assembly (`fbank_fft256_avx2`,
    `fbank_mel_dot_avx2`, `qasr_argmax_f32_avx2`) with an identical C99 fallback.
- **Inference (`quran_asr.c`)**:
  - Zero per-step heap allocations in the inference loop: pre-wired input/output
    names, persistent `x` tensor, zero-copy arena `OrtValue` cache handoff, and
    direct decoding from `output_values[0]`.
  - Bounded sliding-window audio compaction (`O(1)` memory for long streams) and
    dynamically growing UTF-8 transcript buffer.
- **CTC decoding (`ctc.c`)**:
  - Standard CTC greedy collapse with `BLANK_ID` repeat-state reset and
    mean top-1 `exp(log_prob)` confidence.

## Build & validation

```bash
make                       # builds libquran_asr.a, libquran_asr.so, quran_asr
make test                  # unit tests + fbank golden (no model/ORT needed)
make golden                # 8 s Al-Fātiḥah transcript gate (needs model + ORT)
make bench                 # fbank + CLI timing benchmark
make PREFIX=/usr/local install
```

`ORT_LIB` / `ORT_INC` default to `onnxruntime-dist` (fetched by
`scripts/fetch_deps.sh`) or a local virtualenv; override either to point at
another ONNX Runtime install.
