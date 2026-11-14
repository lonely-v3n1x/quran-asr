# Quran ASR

Real-time, fully offline transcription of Qur'anic recitation on the CPU.

A streaming **zipformer2 CTC** model (251 graphemes + ḥarakāt) runs through
ONNX Runtime in a small C engine, fed by a hand-written Kaldi-compatible
filterbank. Native Linux desktop app (CUI) and a headless validation mode.

| | |
|---|---|
| **Model** | `zipformer_p_arabic_v3.1.int8.onnx` — 73 MB, int8, 251 tokens |
| **Input** | 16 kHz mono float32, 61-frame (610 ms) windows, 48-frame advance |
| **Latency** | ~63 ms avg / 70 ms max per step vs 480 ms budget (~7× headroom) |
| **Accuracy** | 8 s Al-Fātiḥah: 192/192 frames, transcript byte-identical to reference |
| | 46 s Al-Fātiḥah: 1134/1140 frames (99.47 %), one dropped token |
| **Runtime** | CPU only — ONNX Runtime + C99, no GPU, no network |

Verified against a Python reference at three layers (fbank, log-probs, tokens)
— see [docs/VALIDATION.md](docs/VALIDATION.md).

## Layout

```
src/                 C engine and app
  quran_asr.[ch]       public API: init / process / reset / free, callbacks
  fbank.[ch]           Kaldi fbank (80 bins, 25 ms/10 ms, povey, snip_edges=False)
  wav_io.[ch]          WAV reader
  main.c               CUI app: mic capture, WAV playback, headless --file mode
tools/               Python reference + cross-validation harness
  decode_ref.py        reference decoder (the ground truth)
  dump_ref.py          per-step fbank / log-prob dumps
  compare_c_py.py      three-layer C-vs-Python comparison
  compare_fbank.py     fbank golden check
  prove_model_equivalence.py
  benchmark.py         latency + PER
tests/               golden tests and fixtures
  test_fbank.c         fbank golden (no model needed)
  test_step0.c         minimal single-step harness
  data/                audio fixtures (Al-Fātiḥah, 8 s + 46 s)
  golden/              expected fbank + transcript
models/              tokens.txt (committed); *.onnx fetched separately
scripts/             fetch_deps.sh, fetch_models.sh, golden_test.sh
docs/                PHASE0_SUMMARY, VALIDATION, README_MODULE, screenshot
```

Third-party trees (`CUI`, `miniaudio`, ONNX Runtime) and the 73 MB model are
**not committed** — fetch them with the scripts below.

## Quick start

```bash
./scripts/fetch_deps.sh       # CUI, miniaudio, ONNX Runtime
./scripts/fetch_models.sh     # copy model into models/
make                          # builds ./quran_asr
make test                     # fbank golden gate (no model needed)
make golden                   # transcript gate (needs model + build)
./quran_asr                   # GUI
./quran_asr --file tests/data/fatiha8s.raw   # headless validation
```

Model/token paths resolve in this order: `--model`/`--tokens` flags →
`QURAN_ASR_MODEL`/`QURAN_ASR_TOKENS` env → `models/` → `~/Downloads/`.

## Using the engine as a library

`Makefile` installs the headers + binary; the API is documented in
[docs/README_MODULE.md](docs/README_MODULE.md). Minimal flow:

```c
QuranAsr* asr = quran_asr_init(model_path, tokens_path);
quran_asr_set_partial_cb(asr, on_partial, app);
while (audio) quran_asr_process(asr, samples, n);   /* any chunk size */
quran_asr_free(asr);
```

## Validation notes

Gate on **tokens**, not log-prob equality: the model is int8-quantized and
ONNX Runtime's reduction order is not bit-reproducible across processes or
thread counts (a 1-vs-4-thread run moves one step by 0.23 max|diff| while
leaving every argmax intact). Pin `intra_op_num_threads=1` when comparing.
Full analysis in [docs/VALIDATION.md](docs/VALIDATION.md).

## Status / roadmap

- [x] Phase 0 — Python reference decoder, latency gate
- [x] Phase 1 — C engine, CUI app, three-layer validation
- [ ] C engine as a shared library (`libquran_asr.so`, CMake package)
- [ ] WASM build (browser demo)
- [ ] Word-level output via the 31-token verification model
- [ ] Real confidence (log-prob margin) instead of the placeholder
- [ ] PER benchmark per sūrah against `ordered_quran_phonemes.json`