#!/usr/bin/env python3
"""Compare C fbank output against torchaudio reference.

The C engine writes a 61x80 chunk (FBANK_CHUNK_FRAMES x FBANK_NUM_BINS) per
step, one file per step. The torchaudio reference is the whole-file fbank
(100 frames for 1 s of audio), and the C step-k window must equal the
reference slice [k*48, k*48+61).

Usage:
  compare_fbank.py --c <c_fbank.txt> --ref <py_fbank.txt> [--tol 1e-3]
  compare_fbank.py --c-dir <dir> --ref <py_fbank.txt> [--tol 1e-3]
"""
import argparse
import pathlib
import numpy as np


def load_c(path):
    """C engine single-step dump: 61 rows x 80 floats."""
    return np.loadtxt(path)


def load_c_dir(d):
    """C engine per-step dumps: STEP_<k>.txt -> dict {step: 61x80}."""
    d = pathlib.Path(d)
    out = {}
    for p in sorted(d.glob("STEP_*.txt")):
        k = int(p.stem.split("_")[1])
        out[k] = np.loadtxt(p)
    return out


def load_ref(path):
    return np.loadtxt(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c")
    ap.add_argument("--c-dir")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()

    ref = load_ref(args.ref)
    print(f"reference fbank frames : {ref.shape}")

    rc = 0
    worst = 0.0

    if args.c:
        c = load_c(args.c)
        print(f"C fbank frames         : {c.shape}")
        n = min(c.shape[0], ref.shape[0])
        d = np.abs(c[:n] - ref[:n])
        worst = max(worst, float(d.max()))
        ok = worst <= args.tol
        rc = 0 if ok else 1
        print(f"first {n} frames: max|diff|={d.max():.3e} mean={d.mean():.3e} "
              f"{'OK' if ok else 'DIFF'}")
    else:
        steps = load_c_dir(args.c_dir)
        print(f"C fbank steps          : {len(steps)}")
        T_ADVANCE = 48
        for k in sorted(steps):
            c = steps[k]
            lo, hi = k * T_ADVANCE, k * T_ADVANCE + c.shape[0]
            if hi > ref.shape[0]:
                print(f"  step {k:2d}: SKIP (reference has only {ref.shape[0]} frames)")
                continue
            d = np.abs(c - ref[lo:hi])
            m = float(d.max())
            worst = max(worst, m)
            ok = m <= args.tol
            rc = 0 if ok else 1
            print(f"  step {k:2d}: frames[{lo}:{hi}] max|diff|={m:.3e} "
                  f"mean={d.mean():.3e} {'OK' if ok else 'DIFF'}")

    print(f"worst fbank |diff| = {worst:.3e} (tol {args.tol:g})")
    return rc


if __name__ == "__main__":
    import sys
    sys.exit(main())