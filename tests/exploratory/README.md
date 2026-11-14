# Exploratory harnesses

These are ad-hoc debugging programs from the Phase 0/1 bring-up. They are not
built by the top-level `Makefile` and their include paths predate the current
layout (`src/`, `tests/`). Kept for reference.

| File | Purpose |
|---|---|
| `test_onnx_shape.c` | dump model input/output shapes and cache tensor names |
| `test_compare.c` | early C-vs-Python comparison driver |
| `test_io_debug.c` | trace engine feeding/buffering |
| `test_logprobs.c` | print per-frame log-prob matrices |

The maintained harnesses are `../test_fbank.c` (fbank golden) and
`../test_step0.c` (single-step model invocation), plus the `tools/` scripts.