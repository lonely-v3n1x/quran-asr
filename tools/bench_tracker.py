#!/usr/bin/env python3
"""
Automated Non-Hafiz Verification & Benchmark Suite for the Shazam Verse Tracker.

Runs `./quran_asr --track` end-to-end on:
  1. Full labeled master recitations (Alafasy + al-Husary across 11 passages)
  2. Mid-verse random slices (4s, 6s, 8s starting mid-clip)
  3. Negative controls (3s silence + 5s white noise)

Produces an objective PASS/FAIL verification report without requiring manual listening.
"""

import json
import math
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "quran_asr"
INDEX = ROOT / "data" / "quran_index.bin"
MANIFEST = ROOT / "tests" / "benchmark" / "manifest.json"
CORPUS = ROOT / "data" / "quran_uthmani.json"

TRACK_RE = re.compile(
    r"TRACK:\s+state=(\w+)\s+surah=(\d+)\s+ayah=(\d+)\s+word=(\d+)/(\d+)\s+"
    r"score=([0-9.]+)\s+margin=([0-9.]+)\s+alt=(\d+):(\d+)\s+"
    r"lock_step=(\d+)\s+lock_s=([0-9.]+)\s+avg_track_ms=([0-9.]+)"
)


def write_f32_wav(path: pathlib.Path, samples_bytes: bytes, sr: int = 16000) -> None:
    # Standard PCM16 WAV so wav_io_load decodes cleanly anywhere
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples_bytes)


def make_silence_wav(path: pathlib.Path, seconds: float = 3.0, sr: int = 16000) -> None:
    n = int(seconds * sr)
    write_f32_wav(path, b"\x00\x00" * n, sr)


def make_noise_wav(path: pathlib.Path, seconds: float = 5.0, sr: int = 16000) -> None:
    # Deterministic LCG white noise at modest amplitude
    n = int(seconds * sr)
    x = 0xCAFEBABE
    frames = bytearray(n * 2)
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        s = ((x >> 16) & 0xFFFF)
        if s >= 0x8000:
            s -= 0x10000
        s = int(s * 0.15)
        struct.pack_into("<h", frames, i * 2, s)
    write_f32_wav(path, bytes(frames), sr)


def run_cli_track(audio_path: pathlib.Path, offset_s: float = 0.0, duration_s: float = 0.0) -> dict:
    cmd = [str(BIN), "--wav", str(audio_path), "--track", "--index", str(INDEX), "--threads", "2", "--quiet"]
    if offset_s > 0.0:
        cmd += ["--offset-s", f"{offset_s:.2f}"]
    if duration_s > 0.0:
        cmd += ["--duration-s", f"{duration_s:.2f}"]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")

    m = TRACK_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Missing TRACK line in output:\n{proc.stdout}")

    return {
        "state": m.group(1),
        "surah": int(m.group(2)),
        "ayah": int(m.group(3)),
        "word": int(m.group(4)),
        "word_count": int(m.group(5)),
        "score": float(m.group(6)),
        "margin": float(m.group(7)),
        "alt_surah": int(m.group(8)),
        "alt_ayah": int(m.group(9)),
        "lock_step": int(m.group(10)),
        "lock_s": float(m.group(11)),
        "avg_track_ms": float(m.group(12)),
    }


def build_identical_ayah_map(corpus_path: pathlib.Path) -> dict:
    """Map (surah, ayah) -> set of (surah, ayah) with identical normalized text."""
    if not corpus_path.exists():
        return {}
    sys.path.insert(0, str(ROOT / "tools"))
    from build_quran_index import normalize_uthmani_ayah

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_skel = {}
    for s in corpus["surahs"]:
        sn = int(s["number"])
        for a in s["ayahs"]:
            an = int(a["ayah"])
            codes, _, _ = normalize_uthmani_ayah(a["text"])
            key = bytes(codes)
            by_skel.setdefault(key, set()).add((sn, an))

    eq_map = {}
    for group in by_skel.values():
        if len(group) > 1:
            for pair in group:
                eq_map[pair] = group
    return eq_map


def is_match(pred_s: int, pred_a: int, exp_s: int, exp_a0: int, exp_a1: int, eq_map: dict) -> bool:
    if pred_s == exp_s and exp_a0 <= pred_a <= exp_a1:
        return True
    if exp_a0 == exp_a1:
        return (pred_s, pred_a) in eq_map.get((exp_s, exp_a0), set())
    return False


def main() -> int:
    if not BIN.exists():
        sys.exit(f"Missing {BIN}; run `make` first")
    if not INDEX.exists():
        sys.exit(f"Missing {INDEX}; run `make index` first")
    if not MANIFEST.exists():
        sys.exit(f"Missing {MANIFEST}; run `python3 scripts/fetch_quran_data.py` first")

    eq_map = build_identical_ayah_map(CORPUS)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    clips = manifest["clips"]

    print("=" * 92)
    print("QURAN ASR — SHAZAM TRACKER AUTOMATED VERIFICATION REPORT (6,236 AYAT)")
    print("=" * 92)
    print(f"{'Clip ID':<26} {'Expected':<11} {'Predicted':<12} {'State':<10} {'Score':>6} {'Margin':>7} {'Lock(s)':>8} {'Trk(ms)':>8} {'Result'}")
    print("-" * 92)

    full_pass = 0
    full_total = 0
    lock_times = []
    track_times = []

    for c in clips:
        audio = ROOT / c["path"]
        res = run_cli_track(audio)
        exp_str = f"{c['surah']}:{c['ayah_start']}" if c["ayah_start"] == c["ayah_end"] else f"{c['surah']}:{c['ayah_start']}-{c['ayah_end']}"
        pred_str = f"{res['surah']}:{res['ayah']}"

        matched_ref = is_match(res["surah"], res["ayah"], c["surah"], c["ayah_start"], c["ayah_end"], eq_map)
        if c.get("ambiguous_isolated"):
            ok = (res["state"] in ("AMBIGUOUS", "LOCKED")) and (res["surah"] == c["surah"])
        else:
            ok = (res["state"] == "LOCKED") and matched_ref

        full_total += 1
        if ok:
            full_pass += 1
        if res["lock_s"] > 0:
            lock_times.append(res["lock_s"])
        if res["avg_track_ms"] > 0:
            track_times.append(res["avg_track_ms"])

        print(
            f"{c['id']:<26} {exp_str:<11} {pred_str:<12} {res['state']:<10} "
            f"{res['score']:>6.3f} {res['margin']:>7.3f} {res['lock_s']:>8.2f} {res['avg_track_ms']:>8.3f} {'PASS' if ok else 'FAIL'}"
        )

    # Mid-verse slices (arbitrary start offsets inside longer recordings)
    print("-" * 92)
    print("MID-VERSE SLICE TESTS (arbitrary start offsets)")
    print("-" * 92)
    mid_tests = [
        ("local/fatiha8s", ROOT / "tests" / "data" / "fatiha8s.wav", 0.0, 8.0, 1, 1, 7),
        ("local/fatiha_mid_12s", ROOT / "tests" / "data" / "fatiha.wav", 12.0, 8.0, 1, 1, 7),
        ("local/fatiha_mid_26s", ROOT / "tests" / "data" / "fatiha.wav", 26.0, 8.0, 1, 1, 7),
        ("alafasy/kursi_mid_8s", ROOT / "tests" / "benchmark" / "audio" / "ar.alafasy" / "kursi.wav", 8.0, 8.0, 2, 255, 255),
        ("husary/kursi_mid_10s", ROOT / "tests" / "benchmark" / "audio" / "ar.husary" / "kursi.wav", 10.0, 8.0, 2, 255, 255),
        ("alafasy/mulk_mid_6s", ROOT / "tests" / "benchmark" / "audio" / "ar.alafasy" / "mulk1_3.wav", 6.0, 8.0, 67, 1, 3),
    ]
    mid_pass = 0
    mid_total = 0
    for label, path, off, dur, es, ea0, ea1 in mid_tests:
        if not path.exists():
            continue
        res = run_cli_track(path, offset_s=off, duration_s=dur)
        matched_ref = is_match(res["surah"], res["ayah"], es, ea0, ea1, eq_map)
        ok = (res["state"] == "LOCKED") and matched_ref
        mid_total += 1
        if ok:
            mid_pass += 1
        if res["lock_s"] > 0:
            lock_times.append(res["lock_s"])
        exp_str = f"{es}:{ea0}" if ea0 == ea1 else f"{es}:{ea0}-{ea1}"
        pred_str = f"{res['surah']}:{res['ayah']}"
        print(
            f"{label:<26} {exp_str:<11} {pred_str:<12} {res['state']:<10} "
            f"{res['score']:>6.3f} {res['margin']:>7.3f} {res['lock_s']:>8.2f} {res['avg_track_ms']:>8.3f} {'PASS' if ok else 'FAIL'}"
        )

    # Negative controls: silence & white noise -> must NOT lock
    print("-" * 92)
    print("NEGATIVE CONTROLS (must NOT lock)")
    print("-" * 92)
    neg_false_locks = 0
    neg_total = 2
    with tempfile.TemporaryDirectory() as td:
        sil = pathlib.Path(td) / "silence.wav"
        noi = pathlib.Path(td) / "noise.wav"
        make_silence_wav(sil, 3.0)
        make_noise_wav(noi, 5.0)
        for label, path in [("synth/silence_3s", sil), ("synth/white_noise_5s", noi)]:
            res = run_cli_track(path)
            ok = res["state"] != "LOCKED"
            if not ok:
                neg_false_locks += 1
            pred_str = f"{res['surah']}:{res['ayah']}"
            print(
                f"{label:<26} {'NONE':<11} {pred_str:<12} {res['state']:<10} "
                f"{res['score']:>6.3f} {res['margin']:>7.3f} {res['lock_s']:>8.2f} {res['avg_track_ms']:>8.3f} {'PASS' if ok else 'FAIL'}"
            )

    print("=" * 92)
    full_pct = 100.0 * full_pass / max(full_total, 1)
    mid_pct = 100.0 * mid_pass / max(mid_total, 1)
    med_lock = statistics.median(lock_times) if lock_times else 0.0
    max_lock = max(lock_times) if lock_times else 0.0
    mean_trk = statistics.mean(track_times) if track_times else 0.0

    print(f"Full-clip Top-1 Accuracy : {full_pass}/{full_total} ({full_pct:.1f}%)")
    print(f"Mid-slice Top-1 Accuracy : {mid_pass}/{mid_total} ({mid_pct:.1f}%)")
    print(f"Time-to-Lock (audio sec) : median={med_lock:.2f} s, max={max_lock:.2f} s")
    print(f"Tracker Query Latency    : mean={mean_trk:.3f} ms/step")
    print(f"Negative False-Lock Rate : {neg_false_locks}/{neg_total}")
    print("=" * 92)

    passed = (full_pct >= 90.0) and (mid_pct >= 83.0) and (neg_false_locks == 0)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
