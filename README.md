# Quran ASR

Real-time, fully offline transcription of Qur'anic recitation on the CPU.

A streaming **zipformer2 CTC** model (251 graphemes + ḥarakāt) runs through
ONNX Runtime in an optimized C99 engine (`libquran_asr.a` / `libquran_asr.so`),
fed by a double-precision Kaldi-compatible filterbank with runtime-dispatched
**x86-64 AVX2/FMA assembly** kernels (`src/fbank_avx2.S`) and a zero-GUI CLI
(`quran_asr`) powered by `miniaudio`.

| | |
|---|---|
| **Model** | `zipformer_p_arabic_v3.1.int8.onnx` — 73 MB, int8, 251 tokens |
| **Input** | 16 kHz mono float32, 61-frame (610 ms) windows, 48-frame advance |
| **Fbank** | 80-bin Kaldi fbank (256-pt f64 complex FFT + sparse mel), ~0.35 ms/chunk (AVX2) |
| **Runtime** | CPU only — ONNX Runtime + C99 (+ optional x86-64 AVX2/FMA ASM), no GUI |

Verified against a Python reference at three layers (fbank, log-probs, tokens)
— see [docs/VALIDATION.md](docs/VALIDATION.md).

## Layout

```
src/                 C99 + x86-64 AVX2/FMA engine and headless CLI
  quran_asr.[ch]       public API: init / init_ex / process / flush / reset / free
  ctc.c                greedy CTC collapse with blank-reset & confidence
  fbank.[ch]           Kaldi fbank (256-pt f64 FFT, sparse mel, C99 fallback)
  fbank_avx2.S         x86-64 AVX2/FMA kernels (256-pt FFT, mel dot, f32 argmax)
  quran_tracker.[ch]   6,236-ayah Shazam verse tracker & binary index
  quran_tutor.[ch]     deterministic reciter tutor, harakat check & tajwid analyzer
  wav_io.[ch]          miniaudio WAV/FLAC/MP3/OGG reader (16 kHz mono float32)
  main.c               headless CLI: --file, --wav, --mic, --bench, --track, --tutor
wasm/                C99 -> WebAssembly reactor bridge (qasr_wasm.c)
web/                 100% offline browser PWA (IndexedDB + Service Worker + ORT Web)
tools/               Python reference, cross-validation & tracker/tutor benchmarks
tests/               unit, tracker, tutor, WASM parity, fbank golden & transcript gates
models/              tokens.txt (committed); *.onnx fetched separately
scripts/             fetch_deps.sh, fetch_models.sh, fetch_web_deps.sh, golden_test.sh
docs/                PHASE0_SUMMARY, VALIDATION, README_MODULE
```

Third-party trees (`miniaudio`, ONNX Runtime) and the 73 MB model are
**not committed** — fetch them with the scripts below.

## Quick start

```bash
./scripts/fetch_deps.sh        # miniaudio, ONNX Runtime
./scripts/fetch_models.sh      # copy model into models/
python3 scripts/fetch_quran_data.py  # fetch 6,236-ayah corpus + benchmark clips
make index                     # build data/quran_index.bin (3.59 MB)
make                           # builds libquran_asr.a, libquran_asr.{so,dylib,dll}, ./quran_asr
make -j$(nproc)                # parallel build
make NATIVE=1                  # same, tuned for this CPU (-march=native)
make LTO=1                     # same, link-time optimization (~10% faster here)
make test                      # unit + tracker + tutor + fbank golden gate
make golden                    # transcript gate (needs model + ORT)
make bench-tracker             # automated multi-reciter Shazam tracker benchmark
make bench-tutor               # automated 22-clip Reciter Tutor & Tajwid benchmark
./quran_asr --file tests/data/fatiha8s.raw --bench --track
./quran_asr --wav  tests/data/fatiha8s.wav --bench --track
./quran_asr --wav  tests/benchmark/audio/ar.alafasy/fatiha.wav --tutor 1:1-7 --tutor-json
./quran_asr --wav  tests/data/fatiha8s.wav --tutor-auto
./quran_asr --mic --track --tutor-auto
```

### Offline Browser PWA (WASM + ONNX Runtime Web)

```bash
./scripts/fetch_web_deps.sh    # fetch onnxruntime-web@1.22.0 into web/vendor/
make wasm                      # compile C99 DSP/CTC/Tracker/Tutor -> web/wasm/qasr_core.wasm
make web                       # stage assets (tokens.txt, quran_index.bin, *.onnx) -> web/assets/
node tests/test_wasm_parity.mjs # verify WASM bit-exact parity vs C & tutor faults
python3 web/serve.py 8080      # start COOP/COEP local PWA server at http://localhost:8080
```

The desk UI (`web/index.html`) is a single-page dashboard with two modes — verse
tracker and reciter tutor — plus a live waveform, per-step latency/RTF telemetry,
a verse-lock confidence sparkline, a transcript export, and locally stored recent
sessions and a "practise next" list (localStorage, capped at 12 and 8 entries).
Light/dark themes follow the OS until you toggle one. Keyboard: Space records,
R resets, 1/2 switch modes.

Model/token paths resolve in this order: `--model`/`--tokens` flags →
`QURAN_ASR_MODEL`/`QURAN_ASR_TOKENS` env → `models/` → `$HOME/Downloads/`.

## Using the engine as a library

`make install` installs `libquran_asr.a`, `libquran_asr.so`, headers, and the
CLI; the full API is documented in [docs/README_MODULE.md](docs/README_MODULE.md).
Minimal flow:

```c
QuranAsr* asr = quran_asr_init(model_path, tokens_path);
if (!asr) { fprintf(stderr, "%s\n", quran_asr_last_error(NULL)); }
quran_asr_set_partial_cb(asr, on_partial, ctx);
while (audio) quran_asr_process(asr, samples, n);   /* any chunk size */
quran_asr_flush(asr);                               /* decode trailing tail */
quran_asr_free(asr);
```
