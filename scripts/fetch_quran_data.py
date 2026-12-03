#!/usr/bin/env python3
"""
Fetch canonical 6,236-ayah Uthmani Qur'an text and a labeled multi-reciter
benchmark audio pack for automated Shazam tracker verification.

Outputs:
  data/quran_uthmani.json
  tests/benchmark/manifest.json
  tests/benchmark/audio/<reciter>/<clip>.wav (or .mp3)
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BENCH_DIR = ROOT / "tests" / "benchmark"
AUDIO_DIR = BENCH_DIR / "audio"

QURAN_URLS = [
    "https://api.alquran.cloud/v1/quran/quran-uthmani",
    "https://cdn.jsdelivr.net/npm/quran-json@3.1.2/dist/quran.json",
]

RECITERS = ["ar.alafasy", "ar.husary"]

# Diverse passages spanning short, medium, long, muqatta'at, and mutashabihat.
PASSAGES = [
    {"id": "fatiha",   "surah": 1,   "ayah_start": 1,   "ayah_end": 7},
    {"id": "kursi",    "surah": 2,   "ayah_start": 255, "ayah_end": 255},
    {"id": "yasin1_5", "surah": 36,  "ayah_start": 1,   "ayah_end": 5},
    {"id": "rahman1_6","surah": 55,  "ayah_start": 1,   "ayah_end": 6},
    {"id": "rahman13", "surah": 55,  "ayah_start": 13,  "ayah_end": 13},
    {"id": "mulk1_3",  "surah": 67,  "ayah_start": 1,   "ayah_end": 3},
    {"id": "asr",      "surah": 103, "ayah_start": 1,   "ayah_end": 3},
    {"id": "kawthar",  "surah": 108, "ayah_start": 1,   "ayah_end": 3},
    {"id": "ikhlas",   "surah": 112, "ayah_start": 1,   "ayah_end": 4},
    {"id": "falaq",    "surah": 113, "ayah_start": 1,   "ayah_end": 5},
    {"id": "nas",      "surah": 114, "ayah_start": 1,   "ayah_end": 6},
]


def download_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "quran-asr/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_quran_json(dest: pathlib.Path) -> dict:
    if dest.exists():
        data = json.loads(dest.read_text(encoding="utf-8"))
        if isinstance(data, dict) and len(data.get("surahs", [])) == 114:
            print(f"Using existing {dest}")
            return data

    for url in QURAN_URLS:
        print(f"Fetching Qur'an corpus from {url} ...")
        try:
            raw = download_bytes(url, timeout=45)
            parsed = json.loads(raw.decode("utf-8"))
            if "data" in parsed and "surahs" in parsed["data"]:
                surahs = parsed["data"]["surahs"]
                norm = {
                    "source": url,
                    "surahs": [
                        {
                            "number": int(s["number"]),
                            "name_ar": s["name"],
                            "name_en": s["englishName"],
                            "ayahs": [
                                {
                                    "number": int(a["number"]),
                                    "ayah": int(a["numberInSurah"]),
                                    "text": a["text"],
                                }
                                for a in s["ayahs"]
                            ],
                        }
                        for s in surahs
                    ],
                }
            elif isinstance(parsed, list) and len(parsed) == 114:
                gnum = 0
                surahs_out = []
                for s in parsed:
                    ayahs_out = []
                    for a in s["verses"]:
                        gnum += 1
                        ayahs_out.append(
                            {
                                "number": gnum,
                                "ayah": int(a["id"]),
                                "text": a["text"],
                            }
                        )
                    surahs_out.append(
                        {
                            "number": int(s["id"]),
                            "name_ar": s["name"],
                            "name_en": s.get("transliteration", f"Surah {s['id']}"),
                            "ayahs": ayahs_out,
                        }
                    )
                norm = {"source": url, "surahs": surahs_out}
            else:
                continue

            total_ayahs = sum(len(s["ayahs"]) for s in norm["surahs"])
            if len(norm["surahs"]) != 114 or total_ayahs != 6236:
                raise RuntimeError(f"Unexpected count: {len(norm['surahs'])} surahs, {total_ayahs} ayahs")

            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Saved {dest} (114 surahs, {total_ayahs} ayahs)")
            return norm
        except Exception as exc:
            print(f"Warning: failed {url}: {exc}", file=sys.stderr)

    raise RuntimeError("All Qur'an corpus URLs failed")


def build_global_map(corpus: dict) -> dict:
    gmap = {}
    for s in corpus["surahs"]:
        sn = s["number"]
        for a in s["ayahs"]:
            gmap[(sn, a["ayah"])] = a["number"]
    return gmap


def concat_mp3_to_wav(mp3_paths: list[pathlib.Path], out_wav: pathlib.Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        list_file = out_wav.with_suffix(".concat.txt")
        list_file.write_text(
            "".join(f"file '{p.resolve()}'\n" for p in mp3_paths),
            encoding="utf-8",
        )
        try:
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_f32le", str(out_wav),
            ]
            subprocess.run(cmd, check=True)
            return True
        finally:
            list_file.unlink(missing_ok=True)
    return False


def fetch_benchmark_audio(corpus: dict) -> None:
    gmap = build_global_map(corpus)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    clips = []

    for reciter in RECITERS:
        rec_dir = AUDIO_DIR / reciter
        rec_dir.mkdir(parents=True, exist_ok=True)
        for p in PASSAGES:
            s = p["surah"]
            a0, a1 = p["ayah_start"], p["ayah_end"]
            out_wav = rec_dir / f"{p['id']}.wav"

            if not out_wav.exists():
                mp3_files = []
                for a in range(a0, a1 + 1):
                    gnum = gmap[(s, a)]
                    mp3_path = rec_dir / f"_ayah_{gnum}.mp3"
                    if not mp3_path.exists():
                        url = f"https://cdn.islamic.network/quran/audio/128/{reciter}/{gnum}.mp3"
                        mp3_path.write_bytes(download_bytes(url, timeout=30))
                    mp3_files.append(mp3_path)

                if not concat_mp3_to_wav(mp3_files, out_wav):
                    # Fallback if ffmpeg is absent: keep single-ayah mp3 or skip multi-ayah concat
                    if len(mp3_files) == 1:
                        out_mp3 = rec_dir / f"{p['id']}.mp3"
                        shutil.copy2(mp3_files[0], out_mp3)
                        out_wav = out_mp3
                    else:
                        print(f"Warning: ffmpeg missing, storing ayah {s}:{a0} only for {p['id']}")
                        out_mp3 = rec_dir / f"{p['id']}.mp3"
                        shutil.copy2(mp3_files[0], out_mp3)
                        out_wav = out_mp3
                        a1 = a0
                else:
                    for mp in mp3_files:
                        mp.unlink(missing_ok=True)

            clips.append(
                {
                    "id": f"{reciter}/{p['id']}",
                    "reciter": reciter,
                    "surah": s,
                    "ayah_start": a0,
                    "ayah_end": a1,
                    "path": str(out_wav.relative_to(ROOT)),
                    "ambiguous_isolated": (s == 55 and a0 == 13 and a1 == 13),
                }
            )
            print(f"  ready: {reciter}/{p['id']} ({s}:{a0}-{a1})")

    manifest = {"clips": clips}
    (BENCH_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {BENCH_DIR / 'manifest.json'} ({len(clips)} clips)")


def main() -> int:
    corpus = fetch_quran_json(DATA_DIR / "quran_uthmani.json")
    if "--corpus-only" not in sys.argv:
        fetch_benchmark_audio(corpus)
    return 0


if __name__ == "__main__":
    sys.exit(main())
