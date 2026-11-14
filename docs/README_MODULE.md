# Quran ASR — reusable C module

Streaming CTC decoder for Arabic Qur'an recitation, powered by ONNX Runtime.
This is the reusable library (`quran_asr.c` / `quran_asr.h`); `main.c` is the
demo app that uses it.

## Layout

```
quran-asr/
├── src/
│   ├── quran_asr.h     # public API
│   ├── quran_asr.c     # engine: ONNX session, streaming cache, CTC decode
│   ├── fbank.h/.c      # Kaldi fbank (80-bin, 25ms/10ms, povey, snip_edges=False)
│   ├── wav_io.h/.c     # WAV reader
│   └── main.c          # CUI demo app (not part of the library)
├── models/             # put the .onnx + tokens.txt here
├── tests/              # golden fixtures + harnesses
├── quran_asr           # built binary (GUI + headless)
└── docs/README_MODULE.md  # this file
```

## Public API (`quran_asr.h`)

```c
#include "quran_asr.h"

/* One-time setup. model_path / tokens_path are strdup'd internally, so the
 * caller may free them afterwards. NULL is returned and the error is in
 * quran_asr_last_error(). */
QuranAsr* quran_asr_init(const char* model_path, const char* tokens_path);
void        quran_asr_free(QuranAsr* asr);

/* Feed audio in any chunk size; the engine buffers internally and runs an
 * inference step every 10 000 samples (61 fbank frames, 48-frame advance).
 * Returns true when a step completed. */
bool quran_asr_process(QuranAsr* asr, const float* samples, int count);

/* Callbacks. partial_cb fires after every step with the running transcript;
 * final_cb is reserved for end-of-stream flushing. */
void quran_asr_set_partial_cb(QuranAsr* asr, QuranAsrPartialCb cb, void* user_data);
void quran_asr_set_final_cb(QuranAsr* asr, QuranAsrFinalCb cb, void* user_data);

/* State. */
void quran_asr_reset(QuranAsr* asr);
const char* quran_asr_get_transcript(QuranAsr* asr);
int quran_asr_get_step_count(QuranAsr* asr);
int quran_asr_get_audio_len(QuranAsr* asr);

/* Diagnostics. */
const char* quran_asr_last_error(QuranAsr* asr);
const char* quran_asr_version(void);
```

## Path resolution

The binary resolves model/token paths in this order:

1. `--model` / `--tokens` CLI flags
2. `QURAN_ASR_MODEL` / `QURAN_ASR_TOKENS` environment variables
3. compiled default `models/zipformer_p_arabic_v3.1.int8.onnx`
4. `/home/ysre/Downloads/` fallback

So `./quran_asr` works from any working directory as long as the model is in
`models/`.

## Headless validation (QASR_DUMP_* hooks)

The dump hooks are the cross-validation harness against `decode_ref.py`:

```bash
# from the repository root
QASR_DUMP_LP=/tmp/lp_c.txt QASR_DUMP_FBANK=/tmp/fb_c.txt \
    QASR_DUMP_CACHE=/tmp/cache_c.txt \
    ./quran_asr --file tests/data/fatiha8s.raw
python3 tools/compare_c_py.py --ref /tmp/ref --c-lp /tmp/lp_c.txt --c-fbank /tmp/fb_c.txt
```

Gate on **tokens** (layer 3), not log-prob numeric equality: the model is
int8-quantized and ONNX Runtime's reduction order is not bit-reproducible
across processes or thread counts (see `VALIDATION.md` §4.2).

## Build

```bash
# from the repository root
make                       # links against ORT_LIB
make test                  # fbank golden
make golden                # transcript golden (needs model)
make PREFIX=/usr/local install
```

`ORT_LIB` / `ORT_INC` default to `onnxruntime-dist` (fetched by
`scripts/fetch_deps.sh`) or the local virtualenv; override either to point at
a different ONNX Runtime install.