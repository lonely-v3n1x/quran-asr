# Phase 0: Python Reference Decoder — COMPLETE ✅

## Models Verified
| Model | Type | Tokens | Input | Output | Use Case |
|-------|------|--------|-------|--------|----------|
| `zipformer_p_arabic_v3.1.int8.onnx` | Streaming CTC | 251 (graphemes + harakat) | (1, 61, 80) | log_probs (1, 12, 251) + 98 cache tensors | Live phoneme feedback |
| `model.int8.onnx` | Non-streaming CTC | 31 (Arabic letters only) | (1, T, 80) + (1,) x_lens | log_probs (1, T_out, 31) | Final letter verification |

## Streaming Protocol (zipformer v3.1)
- **Input**: 61 frames of 80-bin kaldi fbank (610 ms at 10 ms/frame)
- **Advance**: 48 frames per step (480 ms real-time factor)
- **Output**: 12 log_prob frames per step (50 Hz × downsampling 2 = 25 Hz output rate)
- **Cache**: 98 tensors (6 per encoder layer × 16 layers = 96 + embed_states + processed_lens)

## Kaldi Fbank Settings (Strict)
```python
kaldi.fbank(
    num_mel_bins=80,
    frame_length=25.0,
    frame_shift=10.0,
    sample_frequency=16000,
    dither=0.0,
    snip_edges=False,
    window_type="povey"
)
```

## Latency Results (CPU, ONNX Runtime 1.31.1)
| Metric | Value | Budget | Status |
|--------|-------|--------|--------|
| Avg latency/step | 63 ms | 480 ms | ✅ PASS |
| Max latency/step | 70 ms | 480 ms | ✅ PASS |
| Steps tested | 3 | — | — |

## Files Created
- `tools/decode_ref.py` — Clean reference decoder
- `tools/benchmark.py` — PER + latency benchmark

## Key Implementation Details

### Cache Initialization
```python
def reset_cache():
    cache = {}
    for inp in sess.get_inputs():
        name = inp.name
        shape = [s if isinstance(s, int) else 1 for s in inp.shape]
        if name == "embed_states":
            cache[name] = np.zeros([1, 128, 3, 19], dtype=np.float32)
        elif name == "processed_lens":
            cache[name] = np.array([0], dtype=np.int64)
        else:
            cache[name] = np.zeros(shape, dtype=np.float32)
    return cache
```

### Streaming Step
```python
def step(frames, cache):
    x = np.expand_dims(frames, 0).astype(np.float32)  # (1, 61, 80)
    feeds = {"x": x}
    feeds.update(cache)
    outs = sess.run(None, feeds)
    log_probs = outs[0]
    new_cache = {name: outs[1+i] for i, name in enumerate(OUT_KEYS)}
    return log_probs[0], new_cache
```

### Output Mapping (from model metadata)
- `new_cached_key_0` through `new_cached_conv2_15` (96 tensors, 6 per layer × 16 layers)
- `new_embed_states` (shape [1, 128, 3, 19])
- `new_processed_lens` (shape [1], advances by 24 per step = 48 input frames at stride 2)

## Next: Phase 1 — Native Desktop + Web WASM (CUI + ONNX Runtime)
- Port streaming loop to C using CUI (@yappologistic/cui)
- ONNX Runtime C API for inference
- Target: Linux native + WASM (clang --target=wasm32 + wasm-ld)
- Real-time audio input via miniaudio (native) / Web Audio API (WASM)