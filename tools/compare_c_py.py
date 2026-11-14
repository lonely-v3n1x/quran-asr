#!/usr/bin/env python3
"""
Token-by-token cross-validation of the C engine against decode_ref.py.

Compares three layers, in the order a disagreement should be diagnosed:
  1. fbank   -- C step k frames vs whole-file reference frames [k*48, k*48+61)
  2. log_probs -- C step k matrix vs reference step k matrix
  3. tokens  -- per-frame argmax ids and the streamed greedy transcript

Usage:
  compare_c_py.py --ref /tmp/ref --c-lp /tmp/lp_c.txt --c-fbank /tmp/fb_c.txt \
                  [--tokens tools/../models/tokens.txt] [--tol 1e-3]
"""

import argparse
import os
import pathlib
import sys

import numpy as np

T_ADVANCE = 48
BLANK_ID = 250


def load_c_matrix_dump(path):
    """Parse files written as 'STEP n T t V v' header + t rows of v floats."""
    steps = []
    cur = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("STEP"):
                head = line.split()
                cur = {"step": int(head[1]), "T": int(head[3]), "V": int(head[5]), "rows": []}
                steps.append(cur)
            else:
                cur["rows"].append([float(x) for x in line.split()])
    out = []
    for s in steps:
        arr = np.asarray(s["rows"], dtype=np.float32)
        assert arr.shape == (s["T"], s["V"]), f"shape {arr.shape} != {(s['T'], s['V'])}"
        out.append(arr)
    return out


def load_ref_fbank(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append([float(x) for x in line.split()])
    return np.asarray(rows, dtype=np.float32)


def load_c_fbank(path):
    steps = {}
    cur = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("STEP"):
                cur = int(line.split()[1])
                steps[cur] = []
            else:
                steps[cur].append([float(x) for x in line.split()])
    return {k: np.asarray(v, dtype=np.float32) for k, v in steps.items()}


def load_tokens(path):
    ids = [""] * 251
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) == 2 and parts[1].isdigit():
                ids[int(parts[1])] = parts[0]
    return ids


def greedy_per_step(ids, vocab, carry_prev=False):
    """decode_ref.py semantics by default: repeat-collapse state resets per step."""
    text = []
    prev = None
    for i in ids:
        i = int(i)
        if i == BLANK_ID or i == prev:
            prev = i
            continue
        text.append(vocab[i])
        prev = i
    return "".join(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference dump directory")
    ap.add_argument("--c-lp", required=True)
    ap.add_argument("--c-fbank", required=True)
    ap.add_argument("--tokens", default=str(
        pathlib.Path(os.environ.get(
            "QURAN_ASR_TOKENS",
            pathlib.Path(__file__).resolve().parent.parent / "models" / "tokens.txt"))))
    ap.add_argument("--tol", type=float, default=1e-3, help="max |diff| for fbank")
    ap.add_argument("--tol-logp", type=float, default=None,
                    help="gate log_probs at this max|diff| (default: report only)")
    ap.add_argument("--strict", action="store_true",
                    help="also fail when log_probs deviate beyond --tol-logp")
    args = ap.parse_args()

    refdir = pathlib.Path(args.ref)
    vocab = load_tokens(args.tokens)

    ref_fb = load_ref_fbank(refdir / "fbank_ref.txt")
    ref_lp = load_c_matrix_dump(refdir / "logp_ref.txt")
    c_lp = load_c_matrix_dump(args.c_lp)
    c_fb = load_c_fbank(args.c_fbank)

    print(f"reference fbank frames : {ref_fb.shape}")
    print(f"reference steps        : {len(ref_lp)}")
    print(f"C steps (log_probs)    : {len(c_lp)}")
    print(f"C steps (fbank)        : {len(c_fb)}")

    rc = 0

    # ---------------- layer 1: fbank ----------------
    print("\n=== 1. fbank (C step window vs whole-file reference slice) ===")
    worst = 0.0
    for k in sorted(c_fb):
        lo, hi = k * T_ADVANCE, k * T_ADVANCE + 61
        if hi > ref_fb.shape[0]:
            print(f"  step {k:2d}: SKIP (reference has only {ref_fb.shape[0]} frames)")
            continue
        d = np.abs(c_fb[k] - ref_fb[lo:hi])
        m = float(d.max())
        worst = max(worst, m)
        status = "OK " if m <= args.tol else "DIFF"
        print(f"  step {k:2d}: frames[{lo}:{hi}]  max|diff|={m:.3e}  mean={d.mean():.3e}  {status}")
        if m > args.tol:
            rc = 1
    print(f"  worst fbank |diff| = {worst:.3e} (tol {args.tol:g})")

    # ---------------- layer 2: log_probs ----------------
    print("\n=== 2. log_probs (per step, per frame, per vocab entry) ===")
    n = min(len(ref_lp), len(c_lp))
    if len(ref_lp) != len(c_lp):
        print(f"  step-count mismatch: ref {len(ref_lp)} vs C {len(c_lp)}")
        rc = 1
    worst_lp = 0.0
    for k in range(n):
        a, b = ref_lp[k], c_lp[k]
        if a.shape != b.shape:
            print(f"  step {k:2d}: SHAPE MISMATCH ref{a.shape} vs C{b.shape}")
            rc = 1
            continue
        d = np.abs(a - b)
        m = float(d.max())
        worst_lp = max(worst_lp, m)
        agree = float((np.argmax(a, axis=-1) == np.argmax(b, axis=-1)).mean()) * 100.0
        status = "OK " if m <= (args.tol_logp or args.tol) else "drift"
        print(f"  step {k:2d}: max|diff|={m:.3e}  mean={d.mean():.3e}  argmax agree={agree:6.2f}%  {status}")
        if args.strict and args.tol_logp is not None and m > args.tol_logp:
            rc = 1
    print(f"  worst log_probs |diff| = {worst_lp:.3e}")
    print("  NOTE: this model is int8-quantized, so a feature difference of ~3e-4 (the")
    print("        reference's own float32 FFT rounding) is amplified to ~0.4 in log-probs")
    print("        while every argmax stays identical. Gate with --strict --tol-logp N if")
    print("        you need numeric equality; token equality is checked in layer 3.")

    # ---------------- layer 3: tokens ----------------
    print("\n=== 3. tokens (per-frame argmax ids + streamed transcript) ===")
    ref_text = []
    c_text = []
    total_frames = 0
    match_frames = 0
    first_mismatch = None
    for k in range(n):
        a_ids = np.argmax(ref_lp[k], axis=-1).astype(int)
        b_ids = np.argmax(c_lp[k], axis=-1).astype(int)
        same = a_ids == b_ids
        match_frames += int(same.sum())
        total_frames += int(same.size)
        if not same.all() and first_mismatch is None:
            bad = np.nonzero(~same)[0]
            t = int(bad[0])
            first_mismatch = (k, t, int(a_ids[t]), int(b_ids[t]),
                              float(ref_lp[k][t, a_ids[t]]), float(c_lp[k][t, b_ids[t]]))
        ref_text.append(greedy_per_step(a_ids, vocab))
        c_text.append(greedy_per_step(b_ids, vocab))
        mark = "OK" if same.all() else f"{int((~same).sum())}/{same.size} frames differ"
        print(f"  step {k:2d}: {mark}")
        print(f"           ref: {greedy_per_step(a_ids, vocab)!r}")
        print(f"           C  : {greedy_per_step(b_ids, vocab)!r}")

    print(f"\n  frame-level argmax agreement: {match_frames}/{total_frames} "
          f"({100.0*match_frames/max(total_frames,1):.2f}%)")
    if match_frames != total_frames:
        rc = 1
    if first_mismatch:
        k, t, ra, ca, rv, cv = first_mismatch
        print(f"  first divergence: step {k} frame {t}  ref_id={ra} ({vocab[ra]!r}, {rv:.4f})"
              f"  C_id={ca} ({vocab[ca]!r}, {cv:.4f})")

    ref_full = "".join(ref_text)
    c_full = "".join(c_text)
    print(f"\n  REF transcript: {ref_full!r}")
    print(f"  C   transcript: {c_full!r}")
    print(f"  identical: {ref_full == c_full}")
    if ref_full != c_full:
        rc = 1
        for i, (x, y) in enumerate(zip(ref_full, c_full)):
            if x != y:
                print(f"  first text difference at char {i}: ref {x!r} vs C {y!r}")
                break

    print("\nRESULT:", "PASS - C is token-for-token identical to the reference"
          if rc == 0 else "FAIL - see diffs above")
    return rc


if __name__ == "__main__":
    sys.exit(main())
