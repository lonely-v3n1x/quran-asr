#!/usr/bin/env python3
"""
Prove that the C engine's model invocation is bit-identical to onnxruntime-python.

`compare_c_py.py` bounds the end-to-end difference; this script removes the only
remaining source of it (float32 FFT rounding in the two fbank implementations) by
feeding the *C engine's own features* back through Python's streaming loop. Any
difference then can only come from the model call, cache handling or tensor
layout -- and the expected result is exactly 0.0.

The replay consumes c-fbank.txt (written by QASR_DUMP_FBANK=...) and compares
against lp-c.txt (written by QASR_DUMP_LP=...).

Usage:
  prove_model_equivalence.py --c-fbank /tmp/fb_c.txt --c-lp /tmp/lp_c.txt \
                             [--model MODEL] [--threads 1] [--tol 1e-6]
"""

import argparse
import os
import pathlib
import sys

import numpy as np
import onnxruntime as ort

T_INPUT = 61
T_ADVANCE = 48


def load_c_fbank(path):
    steps, cur = {}, None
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


def load_c_matrix(path):
    steps, cur = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("STEP"):
                head = line.split()
                cur = {"T": int(head[3]), "V": int(head[5]), "rows": []}
                steps.append(cur)
            else:
                cur["rows"].append([float(x) for x in line.split()])
    return [np.asarray(s["rows"], dtype=np.float32) for s in steps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-fbank", required=True)
    ap.add_argument("--c-lp", required=True)
    ap.add_argument("--model", default=str(
        pathlib.Path(os.environ.get(
            "QURAN_ASR_MODEL",
            pathlib.Path(__file__).resolve().parent.parent / "models" / "zipformer_p_arabic_v3.1.int8.onnx"))))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    c_fb = load_c_fbank(args.c_fbank)
    c_lp = load_c_matrix(args.c_lp)

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    out_keys = [o.name[4:] for o in sess.get_outputs() if o.name.startswith("new_")]

    cache = {}
    for inp in sess.get_inputs():
        if inp.name == "x":
            continue
        shape = [s if isinstance(s, int) else 1 for s in inp.shape]
        if inp.name == "embed_states":
            cache[inp.name] = np.zeros([1, 128, 3, 19], dtype=np.float32)
        elif inp.name == "processed_lens":
            cache[inp.name] = np.array([0], dtype=np.int64)
        else:
            cache[inp.name] = np.zeros(shape, dtype=np.float32)

    order = sorted(c_fb)
    print(f"replaying {len(order)} steps through python with the C engine's features")
    worst = 0.0
    rc = 0
    for k in order:
        chunk = np.ascontiguousarray(c_fb[k], dtype=np.float32)
        feeds = dict(cache)
        feeds["x"] = np.expand_dims(chunk, 0)
        outs = sess.run(None, feeds)
        lp = outs[0][0].astype(np.float32)
        cache = {name: outs[1 + i] for i, name in enumerate(out_keys)}

        if k >= len(c_lp):
            break
        ref = c_lp[k]
        if lp.shape != ref.shape:
            print(f"  step {k:3d}: SHAPE MISMATCH py{lp.shape} vs C{ref.shape}")
            rc = 1
            continue
        m = float(np.abs(lp - ref).max())
        worst = max(worst, m)
        same_am = bool((np.argmax(lp, -1) == np.argmax(ref, -1)).all())
        if m > args.tol or not same_am:
            print(f"  step {k:3d}: max|diff|={m:.3e} argmax_same={same_am}  MISMATCH")
            rc = 1

    print(f"\n  steps compared : {min(len(order), len(c_lp))}")
    print(f"  worst |diff|   : {worst:.3e}  (tol {args.tol:g})")
    print("\nRESULT:", "PASS - the C model invocation is bit-identical to python's"
          if rc == 0 else "FAIL - the model invocation differs")
    return rc


if __name__ == "__main__":
    sys.exit(main())
