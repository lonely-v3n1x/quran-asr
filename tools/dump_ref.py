#!/usr/bin/env python3
"""
Dump every intermediate the C engine also produces, for token-by-token
cross-validation of src/quran_asr.c against decode_ref.py.

Outputs
  <out>/fbank_ref.txt   whole-file kaldi fbank, one frame per line (80 floats)
  <out>/logp_ref.txt    per-step log_probs, "STEP n T t V v" header + t rows
  <out>/tokens_ref.txt  per-step argmax ids and per-step greedy transcript

Precision is %.9g / float32-exact so a diff can distinguish real numeric drift
from formatting noise.

Usage: dump_ref.py <wavfile> <outdir>
"""

import sys
import os
import pathlib
import numpy as np
import torch
import onnxruntime as ort
import soundfile as sf
from torchaudio.compliance import kaldi

MODEL_PATH = pathlib.Path(os.environ.get(
    "QURAN_ASR_MODEL",
    pathlib.Path(__file__).resolve().parent.parent / "models" / "zipformer_p_arabic_v3.1.int8.onnx"))
TOKENS_PATH = pathlib.Path(os.environ.get(
    "QURAN_ASR_TOKENS",
    pathlib.Path(__file__).resolve().parent.parent / "models" / "tokens.txt"))

T_INPUT = 61
T_ADVANCE = 48
BLANK_ID = 250


def exact_fbank(samples: np.ndarray) -> np.ndarray:
    """Float64 kaldi fbank, identical parameters, computed without torchaudio.

    Reproduces snip_edges=False framing with reflection at the true file
    boundaries: padded = [s[119..0], s, s[n-1..0]] and frame k spans
    [k*160-120, k*160+280). Mel banks come from torchaudio's own float32 table
    but all accumulation is float64, so the result is the exact value the
    float32 implementations can only approximate.
    """
    from torchaudio.compliance.kaldi import get_mel_banks

    n = len(samples)
    pad = 400 // 2 - 160 // 2                      # 120
    padded = np.concatenate([samples[:pad][::-1], samples, samples[::-1]]).astype(np.float64)
    m = (n + 160 // 2) // 160                      # torchaudio's frame count

    idx = np.arange(m)[:, None] * 160 + np.arange(400)[None, :]
    frames = padded[idx]                           # (m, 400)

    frames = frames - frames.mean(axis=1, keepdims=True)

    pre = frames.copy()
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    pre[:, 0] = frames[:, 0] - 0.97 * frames[:, 0]

    win = (torch.hann_window(400, periodic=False) ** 0.85).numpy().astype(np.float64)
    pre = pre * win

    spec = np.zeros((m, 512), dtype=np.float64)
    spec[:, :400] = pre
    power = np.abs(np.fft.rfft(spec, axis=1)) ** 2  # (m, 257)

    mel, _ = get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
    mel = mel.numpy().astype(np.float64)            # (80, 256)
    power = power[:, :256]                          # rfft Nyquist bin carries no weight

    energy = power @ mel.T                          # (m, 80)
    return np.log(np.maximum(energy, 1.1920928955078125e-07)).astype(np.float32)


def main() -> int:
    if len(sys.argv) < 3:
        sys.exit("usage: dump_ref.py <wavfile> <outdir> [--exact-fbank]")
    wav_path = pathlib.Path(sys.argv[1])
    outdir = pathlib.Path(sys.argv[2])
    exact_fbank_flag = "--exact-fbank" in sys.argv
    outdir.mkdir(parents=True, exist_ok=True)

    # tokens
    tok_ids = [""] * 251
    with open(TOKENS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) == 2 and parts[1].isdigit():
                tok_ids[int(parts[1])] = parts[0]
    vocab = {i: t for i, t in enumerate(tok_ids)}

    samples, sr = sf.read(wav_path)
    if sr != 16000:
        sys.exit(f"need 16000 Hz, got {sr}")
    samples = np.asarray(samples, dtype=np.float32).flatten()
    print(f"Audio: {len(samples)} samples ({len(samples)/16000:.2f}s)")

    # --- whole-file fbank (this is the ground truth the C side must reproduce)
    #
    # --exact-fbank replaces torchaudio's float32 kaldi.fbank with a float64
    # computation. torchaudio's own float32 FFT rounding is ~3.6e-4 in log-mel
    # space, which this int8 model amplifies to ~0.3 in log-probs -- enough to
    # flip statistically tied frames. Computing the reference in float64 makes
    # it exact, so any remaining disagreement is a real logic difference.
    if exact_fbank_flag:
        fb_np = exact_fbank(samples)
    else:
        waveform = torch.from_numpy(samples).unsqueeze(0)
        fb = kaldi.fbank(
            waveform,
            num_mel_bins=80,
            frame_length=25.0,
            frame_shift=10.0,
            sample_frequency=16000,
            dither=0.0,
            snip_edges=False,
            window_type="povey",
        )
        fb_np = fb.numpy().astype(np.float32)
    T_total = fb_np.shape[0]
    print(f"fbank frames: {T_total}")

    with open(outdir / "fbank_ref.txt", "w") as f:
        for t in range(T_total):
            f.write(" ".join("%.9g" % v for v in fb_np[t]) + "\n")

    # --- streaming steps
    #
    # Pin intra_op threads to 1: this int8 zipformer's parallel matmul is not
    # bit-reproducible across thread counts (measured: 0.23 max |diff| between
    # 1 and 4 threads on a single step, growing as cache state feeds back). With
    # 1 thread the reference agrees with the C engine to ~1e-7; with default
    # threading it drifts to ~0.7 while still decoding the same tokens.
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_PATH), so, providers=["CPUExecutionProvider"])
    new_out_names = {o.name[4:]: o.name for o in sess.get_outputs() if o.name.startswith("new_")}
    out_keys = list(new_out_names.keys())

    cache = {}
    for inp in sess.get_inputs():
        name = inp.name
        if name == "x":
            # Never store "x" in the cache: it would overwrite the real features
            # when merged into the feeds (the bug that made decode_ref.py decode
            # silence).
            continue
        shape = [s if isinstance(s, int) else 1 for s in inp.shape]
        if name == "embed_states":
            cache[name] = np.zeros([1, 128, 3, 19], dtype=np.float32)
        elif name == "processed_lens":
            cache[name] = np.array([0], dtype=np.int64)
        else:
            cache[name] = np.zeros(shape, dtype=np.float32)

    lp_f = open(outdir / "logp_ref.txt", "w")
    tok_f = open(outdir / "tokens_ref.txt", "w")

    ptr = 0
    step = 0
    prev = None  # CTC repeat state across steps, matching a streaming decoder
    while ptr < T_total - T_INPUT + 1:
        chunk = np.expand_dims(fb_np[ptr : ptr + T_INPUT], 0)
        feeds = dict(cache)
        feeds["x"] = np.ascontiguousarray(chunk).astype(np.float32)
        outs = sess.run(None, feeds)
        lp = outs[0][0].astype(np.float32)
        cache = {name: outs[1 + i] for i, name in enumerate(out_keys)}

        T_out, V = lp.shape
        lp_f.write(f"STEP {step} T {T_out} V {V}\n")
        for t in range(T_out):
            lp_f.write(" ".join("%.9g" % v for v in lp[t]) + "\n")

        ids = np.argmax(lp, axis=-1)
        tok_f.write(f"STEP {step} " + " ".join(str(int(i)) for i in ids) + "\n")

        # streaming greedy decode: collapse repeats and blanks, carrying `prev`
        chars = []
        for i in ids:
            i = int(i)
            if i == BLANK_ID or i == prev:
                prev = i
                continue
            chars.append(vocab[i])
            prev = i
        tok_f.write(f"TEXT {step} {''.join(chars)}\n")

        ptr += T_ADVANCE
        step += 1

    lp_f.close()
    tok_f.close()
    print(f"steps: {step}")
    print(f"wrote {outdir}/fbank_ref.txt, logp_ref.txt, tokens_ref.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
