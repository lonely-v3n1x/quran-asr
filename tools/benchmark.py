#!/usr/bin/env python3
"""
Phase 0 Benchmark: Evaluate model PER and latency

1. Loads ordered_quran_phonemes.json ground truth
2. Runs streaming inference on test audio (or synthetic for latency-only)
3. Computes Phoneme Error Rate (PER)
4. Verifies latency budget (< 480 ms per 61-frame chunk)
5. Tests non-streaming model (model.int8.onnx) for verification

Usage: python benchmark.py [--verse 1:1] [--audio file.wav]
"""
import json
import os
import pathlib
import time
import argparse
from typing import List, Tuple
import numpy as np

# Paths (overridable via QURAN_ASR_MODELS / QURAN_ASR_MODEL / QURAN_ASR_TOKENS)
ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = pathlib.Path(os.environ.get("QURAN_ASR_MODELS", ROOT / "models"))
MODEL_STREAMING = pathlib.Path(os.environ.get("QURAN_ASR_MODEL", MODELS / "zipformer_p_arabic_v3.1.int8.onnx"))
MODEL_VERIFY    = pathlib.Path(os.environ.get("QURAN_ASR_VERIFY_MODEL", MODELS / "model.int8.onnx"))
TOKENS_PATH     = pathlib.Path(os.environ.get("QURAN_ASR_TOKENS", MODELS / "tokens.txt"))
PHONEMES_PATH   = pathlib.Path(os.environ.get("QURAN_ASR_PHONEMES", ROOT / "data" / "ordered_quran_phonemes.json"))

# Model constants
T_INPUT    = 61       # frames per inference
T_ADVANCE  = 48       # frames advanced per step
MAX_LATENCY = 480.0   # ms
BLANK_ID   = 250

# ------------------------------------------------------------------
# Load tokens
TOK_IDS = [""] * 251
with open(TOKENS_PATH) as f:
    for line in f:
        line = line.strip()
        if not line: continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit():
            TOK_IDS[int(parts[1])] = parts[0]
VOCAB = {i: t for i, t in enumerate(TOK_IDS)}

def greedy_decode(log_probs: np.ndarray) -> str:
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
# Load ground truth phonemes
with open(PHONEMES_PATH) as f:
    QURAN_PHONEMES = json.load(f)

def get_verse_phonemes(verse_key: str) -> str:
    """Get phoneme string for a verse (flattened)"""
    data = QURAN_PHONEMES.get(verse_key, {})
    return data.get("aya_phoneme", "")

# Edit distance for PER
def edit_distance(s1: str, s2: str) -> Tuple[int, int, int, int]:
    n, m = len(s1), len(s2)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    sub = ins = dele = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (0 if s1[i-1]==s2[j-1] else 1):
            if s1[i-1] != s2[j-1]: sub += 1
            i -= 1; j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            ins += 1; j -= 1
        else:
            dele += 1; i -= 1
    return sub, ins, dele, m

def compute_per(pred: str, gt: str) -> float:
    sub, ins, dele, gt_len = edit_distance(pred, gt)
    if gt_len == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return (sub + ins + dele) / gt_len

# ------------------------------------------------------------------
# ONNX Runtime setup
import onnxruntime as ort
import torch
from torchaudio.compliance import kaldi

# Streaming model
stream_sess = ort.InferenceSession(str(MODEL_STREAMING), providers=["CPUExecutionProvider"])

# Output mapping for streaming
STREAM_OUT_KEYS = []
for o in stream_sess.get_outputs():
    if o.name.startswith("new_"):
        STREAM_OUT_KEYS.append(o.name[4:])

def reset_stream_cache():
    cache = {}
    for inp in stream_sess.get_inputs():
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

def stream_step(frames: np.ndarray, cache: dict):
    x = np.expand_dims(frames, 0).astype(np.float32)
    feeds = dict(cache)
    feeds["x"] = x
    outs = stream_sess.run(None, feeds)
    lp = outs[0]
    new_cache = {name: outs[1+i] for i, name in enumerate(STREAM_OUT_KEYS)}
    return lp[0], new_cache

# Verification model (non-streaming)
verify_sess = ort.InferenceSession(str(MODEL_VERIFY), providers=["CPUExecutionProvider"])
# model.int8.onnx: input x [N,T,80], x_lens [N] -> log_probs [N,T_out,31], log_probs_len [N]

# ------------------------------------------------------------------
# Kaldi fbank
def compute_fbank(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    waveform = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
    fb = kaldi.fbank(
        waveform,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        sample_frequency=sr,
        dither=0.0,
        snip_edges=False,
        window_type="povey"
    )
    return fb.numpy()

# ------------------------------------------------------------------
# Benchmark functions
def run_streaming_benchmark(audio: np.ndarray, verse_key: str = None) -> Tuple[str, List[float]]:
    """Run streaming inference on audio, return transcript and timings"""
    fb = compute_fbank(audio)
    T_total = fb.shape[0]
    print(f"Features: {T_total} frames ({T_total * 10:.0f} ms audio)")

    cache = reset_stream_cache()
    transcript_parts = []
    timings = []
    ptr = 0
    step_count = 0

    while ptr < T_total - T_INPUT + 1:
        chunk = fb[ptr:ptr + T_INPUT]
        t0 = time.perf_counter()
        lp, cache = stream_step(chunk, cache)
        t1 = time.perf_counter()
        step_ms = (t1 - t0) * 1000
        timings.append(step_ms)

        transcript_parts.append(greedy_decode(lp))
        ptr += T_ADVANCE
        step_count += 1

    transcript = "".join(transcript_parts)
    return transcript, timings

def run_verification_benchmark(audio: np.ndarray):
    """Run non-streaming verification model on full audio"""
    fb = compute_fbank(audio)
    T = fb.shape[0]
    x = np.expand_dims(fb, 0).astype(np.float32)
    x_lens = np.array([T], dtype=np.int64)
    t0 = time.perf_counter()
    log_probs, log_probs_len = verify_sess.run(None, {"x": x, "x_lens": x_lens})
    t1 = time.perf_counter()
    print(f"Verification model: {log_probs.shape}, T_out={log_probs_len[0]}, latency={(t1-t0)*1000:.1f}ms")
    # Decode with 31-token vocab (indices 0-30 map to Arabic letters)
    ids = np.argmax(log_probs[0, :log_probs_len[0]], axis=-1)
    # Map to tokens (model.int8.onnx uses 0-30 for letters, 31=blank?)
    # We'll just print the indices for now
    return ids

# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verse", help="verse key like '1:1'")
    parser.add_argument("--audio", help="audio file path")
    args = parser.parse_args()

    # Load audio
    import soundfile as sf
    if args.audio:
        samples, sr = sf.read(args.audio)
        if sr != 16000:
            # resample
            samples = np.interp(
                np.linspace(0, len(samples), int(len(samples) * 16000 / sr)),
                np.arange(len(samples)),
                samples
            )
            sr = 16000
        samples = samples.astype(np.float32).flatten()
    elif args.verse:
        # No audio file, generate silence for latency test
        print(f"Verse {args.verse}: using silence for latency test")
        samples = np.zeros(16000 * 2, dtype=np.float32)  # 2s silence
    else:
        samples = np.zeros(16000 * 2, dtype=np.float32)
        args.verse = "1:1"

    # Run streaming benchmark
    print("=" * 60)
    print("STREAMING MODEL (v3.1 int8)")
    print("=" * 60)
    transcript, timings = run_streaming_benchmark(samples, args.verse)

    print(f"\nTRANSCRIPT: {transcript[:150]}...")
    if timings:
        avg_ms = np.mean(timings)
        max_ms = np.max(timings)
        n_pass = sum(1 for t in timings if t <= MAX_LATENCY)
        print(f"Latency: AVG={avg_ms:.1f}ms, MAX={max_ms:.1f}ms")
        print(f"PASS: {n_pass}/{len(timings)} steps within {MAX_LATENCY}ms budget")

    # PER against ground truth
    if args.verse:
        gt = get_verse_phonemes(args.verse)
        if gt:
            print(f"\nGround truth: {gt[:150]}...")
            per = compute_per(transcript, gt)
            print(f"PER: {per:.4f} ({per*100:.2f}%)")

    # Run verification model
    print("\n" + "=" * 60)
    print("VERIFICATION MODEL (model.int8.onnx)")
    print("=" * 60)
    verify_ids = run_verification_benchmark(samples)
    print(f"Verification output indices (first 50): {verify_ids[:50]}")

    # Final gate
    if timings and sum(1 for t in timings if t <= MAX_LATENCY) == len(timings):
        print("\n>>> PHASE 0 GATE: PASSED")
    else:
        print("\n>>> PHASE 0 GATE: FAILED")
        exit(1)