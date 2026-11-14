#!/usr/bin/env python3
"""
Phase 0: Reference decoder for zipformer streaming CTC
Proves the full pipeline: raw PCM → kaldi fbank → ONNX streaming step → CTC decode

Strict requirements (enforced by this reference):
- Kaldi fbank: 80 bins, 25 ms window, 10 ms shift, povey window, dither=0, snip_edges=False
- Input x shape: (N=1, T=61, 80) = 61 frames = 610 ms of audio at 10 ms/frame shift
- Each inference call advances 48 frames of audio (480 ms real-time factor)
- Latency budget: inference must complete in < 480 ms per chunk or live mode is impossible

Usage: python decode_ref.py <wavfile>
"""

import sys
import os
import pathlib
import time
import numpy as np
import torch
from torchaudio.compliance import kaldi
import onnxruntime as ort
import soundfile as sf

# ------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = pathlib.Path(os.environ.get("QURAN_ASR_MODELS", ROOT / "models"))
MODEL_PATH = pathlib.Path(os.environ.get(
    "QURAN_ASR_MODEL", MODELS / "zipformer_p_arabic_v3.1.int8.onnx"))
TOKENS_PATH = pathlib.Path(os.environ.get("QURAN_ASR_TOKENS", MODELS / "tokens.txt"))
MAX_LATENCY  = 480.0  # ms, per model metadata T=61, decode_chunk_len=48

# Streaming constants
T_INPUT    = 61       # frames per inference
T_ADVANCE  = 48       # frames advanced per step (decode_chunk_len)
BLANK_ID   = 250

# Load model
sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])

# Load tokens: id → grapheme (250 = blank)
TOK_IDS = [""] * 251
with open(TOKENS_PATH) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit():
            TOK_IDS[int(parts[1])] = parts[0]
VOCAB = {i: t for i, t in enumerate(TOK_IDS)}
print(f"token 250 = {repr(TOK_IDS[250])}")

# Pre-compute cache tensor names
CACHE_NAMES = [i.name for i in sess.get_inputs() if i.name.startswith("cached_")]
ALL_CACHE_NAMES = ["embed_states", "processed_lens"] + CACHE_NAMES

NEW_OUTPUT_NAMES = {}
for o in sess.get_outputs():
    if o.name.startswith("new_"):
        NEW_OUTPUT_NAMES[o.name[4:]] = o.name
OUT_KEYS = list(NEW_OUTPUT_NAMES.keys())

def reset_cache():
    """Initialize all cache tensors to zeros.

    NOTE: "x" must NOT be placed in this dict. step() merges the cache into the
    feeds after setting feeds["x"], so a zero tensor stored under "x" would
    silently overwrite the real audio features and the model would decode
    silence.
    """
    cache = {}
    for inp in sess.get_inputs():
        name = inp.name
        if name == "x":
            continue
        shape = [s if isinstance(s, int) else 1 for s in inp.shape]
        if name == "embed_states":
            cache[name] = np.zeros([1, 128, 3, 19], dtype=np.float32)
        elif name == "processed_lens":
            cache[name] = np.array([0], dtype=np.int64)
        else:
            cache[name] = np.zeros(shape, dtype=np.float32)
    return cache

def step(frames: np.ndarray, cur_cache: dict):
    """
    Single streaming inference step.
    frames: numpy (61, 80) float32
    Returns: log_probs (T_out, 251), new_cache dict
    """
    x = np.expand_dims(frames, 0).astype(np.float32)  # (1, 61, 80)
    feeds = dict(cur_cache)
    feeds["x"] = x          # set AFTER the cache so "x" can never be clobbered
    outs = sess.run(None, feeds)
    log_probs = outs[0]
    new_cache = {name: outs[1 + i] for i, name in enumerate(OUT_KEYS)}
    return log_probs[0], new_cache

def greedy_decode(log_probs: np.ndarray) -> str:
    """CTC greedy decode: collapse repeats, drop blank."""
    ids = np.argmax(log_probs, axis=-1)
    chars = []
    prev = None
    for i in ids:
        i = int(i)
        if i == BLANK_ID or i == prev:
            prev = i
            continue
        chars.append(VOCAB[i])
        prev = i
    return "".join(chars)

# ------------------------------------------------------------------
if len(sys.argv) < 2:
    sys.exit("usage: decode_ref.py <wavfile>")

wav_path = pathlib.Path(sys.argv[1])
samples, sr = sf.read(wav_path)
if sr != 16000:
    sys.exit(f"need 16000 Hz, got {sr}")

samples = np.asarray(samples, dtype=np.float32).flatten()
print(f"Audio: {len(samples) / 16000:.2f}s ({len(samples)} samples)")
print("=" * 60)

# Compute ALL fbank features at once, then slide window
waveform = torch.from_numpy(samples).unsqueeze(0)
fb = kaldi.fbank(
    waveform,
    num_mel_bins=80,
    frame_length=25.0,
    frame_shift=10.0,
    sample_frequency=16000,
    dither=0.0,
    snip_edges=False,
    window_type="povey"
)
fb_np = fb.numpy()
T_total = fb_np.shape[0]
print(f"Total fbank frames: {T_total}")

cache = reset_cache()
transcript_parts = []
timings = []

ptr = 0
step_count = 0
while ptr < T_total - T_INPUT + 1:
    chunk = fb_np[ptr:ptr + T_INPUT]
    t0 = time.perf_counter()
    lp, cache = step(chunk, cache)
    t1 = time.perf_counter()
    step_ms = (t1 - t0) * 1000
    timings.append(step_ms)

    if step_ms > MAX_LATENCY:
        print(f"WARN step {step_count+1}: {step_ms:.1f} ms > {MAX_LATENCY} ms")
    else:
        print(f"OK   step {step_count+1}: {step_ms:.1f} ms")

    transcript_parts.append(greedy_decode(lp))
    ptr += T_ADVANCE
    step_count += 1

print("=" * 60)
full_transcript = "".join(transcript_parts)
print(f"TRANSCRIPT: {full_transcript}")
if timings:
    avg_ms = np.mean(timings)
    max_ms = np.max(timings)
    ok = sum(1 for t in timings if t <= MAX_LATENCY)
    print(f"Steps: {step_count}, AVG latency: {avg_ms:.1f} ms, MAX: {max_ms:.1f} ms")
    print(f"PASS: {ok}/{len(timings)} within {MAX_LATENCY} ms budget")
    if ok == len(timings):
        print(">>> PHASE 0 GATE: PASSED")
    else:
        print(">>> PHASE 0 GATE: FAILED (latency)")
        sys.exit(1)