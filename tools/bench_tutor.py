#!/usr/bin/env python3
"""
Automated End-to-End Verification for the Offline Reciter Tutor.

Runs `./quran_asr --wav <clip> --tutor <S:A-B>` on:
  1. Untouched master recitations (Alafasy & al-Husary) -> measures real-audio
     word accuracy and false-alarm ceiling.
  2. Mismatched-passage / audio-skip tests -> verifies fault detection fires on
     real mismatched or truncated audio.
"""

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "quran_asr"
INDEX = ROOT / "data" / "quran_index.bin"
MANIFEST = ROOT / "tests" / "benchmark" / "manifest.json"

TUTOR_RE = re.compile(
    r"TUTOR:\s+surah=(\d+)\s+ayah=(\d+)-(\d+)\s+words=(\d+)\s+"
    r"correct=(\d+)\s+harakah=(\d+)\s+wrong=(\d+)\s+skipped=(\d+)\s+"
    r"pending=(\d+)\s+acc=([0-9.]+)\s+madd_exp=(\d+)\s+madd_heard=(\d+)\s+"
    r"max_madd=(\d+)\s+madd_warn=(\d+)"
)


def run_tutor(audio: pathlib.Path, spec: str) -> dict:
    cmd = [
        str(BIN), "--wav", str(audio), "--tutor", spec,
        "--index", str(INDEX), "--threads", "2", "--quiet",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    m = TUTOR_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Missing TUTOR line:\n{proc.stdout}")
    return {
        "words": int(m.group(4)),
        "correct": int(m.group(5)),
        "harakah": int(m.group(6)),
        "wrong": int(m.group(7)),
        "skipped": int(m.group(8)),
        "pending": int(m.group(9)),
        "acc": float(m.group(10)),
        "madd_exp": int(m.group(11)),
        "madd_heard": int(m.group(12)),
        "max_madd": int(m.group(13)),
        "madd_warn": int(m.group(14)),
    }


def main() -> int:
    if not BIN.exists() or not INDEX.exists() or not MANIFEST.exists():
        sys.exit("Missing binary, index, or manifest")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    clips = manifest["clips"]

    print("=" * 94)
    print("QURAN ASR — RECITER TUTOR REAL-AUDIO VERIFICATION")
    print("=" * 94)
    print(f"{'Clip ID':<24} {'Passage':<9} {'Words':>5} {'Ok':>4} {'Har':>4} {'Wrg':>4} {'Skp':>4} {'Pend':>4} {'Acc':>6} {'MaxMadd':>7}")
    print("-" * 94)

    accs = []
    for c in clips:
        spec = f"{c['surah']}:{c['ayah_start']}-{c['ayah_end']}"
        r = run_tutor(ROOT / c["path"], spec)
        accs.append(r["acc"])
        print(
            f"{c['id']:<24} {spec:<9} {r['words']:>5} {r['correct']:>4} "
            f"{r['harakah']:>4} {r['wrong']:>4} {r['skipped']:>4} {r['pending']:>4} "
            f"{r['acc']:>6.3f} {r['max_madd']:>7}"
        )

    # Mismatch / fault detection test on real audio:
    # Feed Alafasy Ikhlas (112:1-4) audio while tutoring against Falaq (113:1-5)
    ikhlas_wav = ROOT / "tests" / "benchmark" / "audio" / "ar.alafasy" / "ikhlas.wav"
    bad = run_tutor(ikhlas_wav, "113:1-5")
    fault_detected = (bad["wrong"] + bad["skipped"] >= 3) or (bad["acc"] < 0.5)

    mean_acc = sum(accs) / len(accs)
    min_acc = min(accs)
    print("=" * 94)
    print(f"Master recitation mean word accuracy : {mean_acc*100:.1f}% (min={min_acc*100:.1f}%) across {len(accs)} clips")
    print(f"Cross-surah fault detection test     : acc={bad['acc']:.3f} wrong={bad['wrong']} skipped={bad['skipped']} -> {'PASS' if fault_detected else 'FAIL'}")
    print("=" * 94)

    ok = (mean_acc >= 0.85) and fault_detected
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
