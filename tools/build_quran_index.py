#!/usr/bin/env python3
"""
Build the compact binary Shazam index (`data/quran_index.bin`) from
`data/quran_uthmani.json`.

Must stay 100% consistent with `quran_tracker_normalize_utf8()` in
`src/quran_tracker.c` for the 27-symbol phonetic skeleton alphabet (1..27).
"""

import json
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "quran_uthmani.json"
OUT_PATH = ROOT / "data" / "quran_index.bin"

# 27-symbol canonical phonetic skeleton (code 0 is reserved as surah sentinel)
SKELETON_CHARS = "بتثجحخدذرزسشصضطظعغفقكلمنهوي"
CHAR_TO_CODE = {ch: i + 1 for i, ch in enumerate(SKELETON_CHARS)}
NUM_SYMS = 28  # 0..27 -> 28^3 = 21952 3-gram buckets

SOLAR_LETTERS = set("تثدذرزسشصضطظلن")
DIACRITICS_AND_MARKS = set(
    [chr(c) for c in range(0x064B, 0x0660)]
    + [chr(c) for c in range(0x06D6, 0x06EE)]
    + [chr(c) for c in range(0x0610, 0x061B)]
    + ["\u0670", "\u0640", "\u0687", "\u06DC", "\u06EA", "\u0619"]
)
DROPPED_CARRIERS = set("اأإآٱءؤئىٲۥۦ")

KASRAH = "\u0650"
DAMMAH = "\u064F"
FATHAH = "\u064E"
SUKUN = "\u0652"
UTHMANI_SUKUN = "\u06E1"
SHADDAH = "\u0651"
DAGGER_ALIF = "\u0670"
ROUNDED_ZERO = "\u06DF"
TANWIN = {"\u064B", "\u064C", "\u064D"}
VOWEL_MARKS = {FATHAH, DAMMAH, KASRAH, SUKUN, UTHMANI_SUKUN, *TANWIN}


def is_combining(ch: str) -> bool:
    return ch in DIACRITICS_AND_MARKS


def parse_word_clusters(word: str):
    """Split a word into [(base_char, marks_str), ...] ignoring leading marks."""
    clusters = []
    for ch in word:
        if is_combining(ch):
            if clusters:
                clusters[-1][1] += ch
        else:
            clusters.append([ch, ""])
    return [(c, m) for c, m in clusters]


def normalize_uthmani_word(word: str) -> list[int]:
    """Convert one Uthmani word into skeleton codes (1..27), uncollapsed."""
    clusters = parse_word_clusters(word)
    out = []
    n = len(clusters)

    for i, (ch, marks) in enumerate(clusters):
        # Small high rounded zero (U+06DF) marks an orthographically silent letter
        if ROUNDED_ZERO in marks:
            continue

        # Definite article solar assimilation:
        # Initial [ا/ٱ] + ل followed by a solar letter with shaddah
        if ch == "ل" and i == 1 and clusters[0][0] in ("ا", "ٱ") and SHADDAH not in marks:
            if i + 1 < n and clusters[i + 1][0] in SOLAR_LETTERS and SHADDAH in clusters[i + 1][1]:
                continue

        # Dagger alif on waw (الصَّلَوٰةِ, الزَّكَوٰةِ, الْحَيَوٰةِ): waw is silent alif-seat
        if ch == "و" and DAGGER_ALIF in marks:
            continue

        # Long-vowel ي after kasrah: unvoweled (no fatha/damma/kasra/shaddah/sukun)
        if ch == "ي" and i > 0:
            prev_marks = clusters[i - 1][1]
            has_own_vowel = any(m in marks for m in (FATHAH, DAMMAH, KASRAH, SHADDAH, SUKUN, UTHMANI_SUKUN))
            if KASRAH in prev_marks and not has_own_vowel:
                continue

        # Long-vowel و after dammah: unvoweled
        if ch == "و" and i > 0:
            prev_marks = clusters[i - 1][1]
            has_own_vowel = any(m in marks for m in (FATHAH, DAMMAH, KASRAH, SHADDAH, SUKUN, UTHMANI_SUKUN))
            if DAMMAH in prev_marks and not has_own_vowel:
                continue

        if ch in DROPPED_CARRIERS:
            continue
        if ch == "ں":
            ch = "ن"
        elif ch == "۾":
            ch = "م"
        elif ch == "ة":
            ch = "ه"

        code = CHAR_TO_CODE.get(ch)
        if code is not None:
            out.append(code)

    return out


def normalize_uthmani_ayah(text: str):
    """Return (collapsed_ayah_codes, word_spans_in_collapsed_ayah, word_utf8_spans)."""
    raw_words = text.split()
    word_raw_codes = []
    word_utf8 = []

    cursor = 0
    for w in raw_words:
        pos = text.find(w, cursor)
        w_bytes_off = len(text[:pos].encode("utf-8"))
        w_bytes_len = len(w.encode("utf-8"))
        cursor = pos + len(w)

        codes = normalize_uthmani_word(w)
        word_raw_codes.append(codes)
        word_utf8.append((w_bytes_off, w_bytes_len))

    # Collapse consecutive identical codes across word boundaries (matches ASR stream!)
    collapsed = []
    word_spans = []  # (rel_skel_off, rel_skel_len)
    for codes in word_raw_codes:
        w_start = len(collapsed)
        for c in codes:
            if not collapsed or collapsed[-1] != c:
                collapsed.append(c)
        w_end = len(collapsed)
        word_spans.append((w_start, w_end - w_start))

    return collapsed, word_spans, word_utf8


def build_index(corpus_path: pathlib.Path, out_path: pathlib.Path) -> None:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    surahs = corpus["surahs"]
    assert len(surahs) == 114, f"Expected 114 surahs, got {len(surahs)}"

    surah_entries = []
    ayah_entries = []
    word_entries = []
    skel_bytes = bytearray()
    utf8_bytes = bytearray()

    basmalah_prefix = surahs[0]["ayahs"][0]["text"].lstrip("\ufeff").strip() + " "

    ayah_idx = 0
    for s in surahs:
        snum = int(s["number"])
        first_ayah_idx = ayah_idx
        name_en = s["name_en"].encode("utf-8")[:31]
        name_ar = s["name_ar"].encode("utf-8")[:47]
        surah_entries.append((first_ayah_idx, len(s["ayahs"]), name_en, name_ar))

        for a in s["ayahs"]:
            anum = int(a["ayah"])
            text = a["text"].lstrip("\ufeff").strip()
            if snum > 1 and anum == 1 and text.startswith(basmalah_prefix):
                text = text[len(basmalah_prefix):].strip()
            t_bytes = text.encode("utf-8")

            collapsed, w_spans, w_utf8 = normalize_uthmani_ayah(text)

            # Collapse boundary across previous ayah in SAME surah if needed
            if skel_bytes and skel_bytes[-1] != 0 and collapsed and skel_bytes[-1] == collapsed[0]:
                # Keep ayah_skel_off pointing to start of this ayah's tokens;
                # trim leading duplicate only from stream concatenation if desired.
                pass

            ayah_skel_off = len(skel_bytes)
            skel_bytes.extend(collapsed)
            ayah_skel_len = len(collapsed)

            ayah_word_off = len(word_entries)
            for (ws_off, ws_len), (wu_off, wu_len) in zip(w_spans, w_utf8):
                word_entries.append((ayah_skel_off + ws_off, ws_len, wu_off, wu_len))

            ayah_utf8_off = len(utf8_bytes)
            utf8_bytes.extend(t_bytes)
            utf8_bytes.append(0)  # NUL terminator

            ayah_entries.append(
                (
                    snum,
                    anum,
                    ayah_skel_off,
                    ayah_skel_len,
                    ayah_word_off,
                    len(w_spans),
                    ayah_utf8_off,
                    len(t_bytes),
                )
            )
            ayah_idx += 1

        # Surah boundary sentinel 0
        skel_bytes.append(0)

    assert ayah_idx == 6236, f"Expected 6236 ayahs, got {ayah_idx}"

    # Build 3-gram inverted index (28^3 = 21952 buckets)
    num_buckets = NUM_SYMS ** 3
    buckets = [[] for _ in range(num_buckets)]
    n_skel = len(skel_bytes)
    for pos in range(n_skel - 2):
        a, b, c = skel_bytes[pos], skel_bytes[pos + 1], skel_bytes[pos + 2]
        if a == 0 or b == 0 or c == 0:
            continue
        g = (a * NUM_SYMS + b) * NUM_SYMS + c
        buckets[g].append(pos)

    gram_offsets = []
    postings = []
    for b in buckets:
        gram_offsets.append(len(postings))
        postings.extend(b)
    gram_offsets.append(len(postings))

    # Pack binary file (naturally aligned structs)
    header_size = 64
    surah_fmt = "<HH32s48s"    # 84 bytes
    ayah_fmt = "<IIIHHHHHH"    # 24 bytes: skel_off, word_off, utf8_off, surah, ayah, skel_len, word_cnt, utf8_len, res
    word_fmt = "<IHHHH"        # 12 bytes: skel_off, skel_len, utf8_rel_off, utf8_len, res

    surah_sec = b"".join(struct.pack(surah_fmt, fa, ac, ne, na) for fa, ac, ne, na in surah_entries)
    ayah_sec = b"".join(
        struct.pack(ayah_fmt, so, wo, uo, s, a, sl, wc, ul, 0)
        for s, a, so, sl, wo, wc, uo, ul in ayah_entries
    )
    word_sec = b"".join(
        struct.pack(word_fmt, so, sl, uo, ul, 0)
        for so, sl, uo, ul in word_entries
    )
    gram_off_sec = struct.pack(f"<{len(gram_offsets)}I", *gram_offsets)
    postings_sec = struct.pack(f"<{len(postings)}I", *postings)

    surah_off = header_size
    ayah_off = surah_off + len(surah_sec)
    word_off = ayah_off + len(ayah_sec)
    skel_off = word_off + len(word_sec)
    # Pad skel_sec to 4-byte boundary before uint32 arrays
    skel_pad = (4 - (len(skel_bytes) % 4)) % 4
    skel_sec = bytes(skel_bytes) + (b"\x00" * skel_pad)
    gram_off = skel_off + len(skel_sec)
    post_off = gram_off + len(gram_off_sec)
    utf8_off = post_off + len(postings_sec)

    header = struct.pack(
        "<4sIIIIIIIIIIIIIII",
        b"QIDX",
        1,
        len(surah_entries),
        len(ayah_entries),
        len(word_entries),
        len(skel_bytes),
        len(postings),
        len(utf8_bytes),
        surah_off,
        ayah_off,
        word_off,
        skel_off,
        gram_off,
        post_off,
        utf8_off,
        0,
    )
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        header + surah_sec + ayah_sec + word_sec + skel_sec + gram_off_sec + postings_sec + bytes(utf8_bytes)
    )
    total_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Built {out_path} ({total_mb:.2f} MB): "
        f"{len(surah_entries)} surahs, {len(ayah_entries)} ayahs, "
        f"{len(word_entries)} words, {len(skel_bytes)} skel chars, {len(postings)} 3-gram postings"
    )

    # Sanity check Al-Fatihah 1:1
    f1_skel = "".join(SKELETON_CHARS[c - 1] for c in skel_bytes[: ayah_entries[0][3]])
    print(f"Sanity 1:1 skeleton: {f1_skel}")


if __name__ == "__main__":
    if not CORPUS_PATH.exists():
        print(f"Missing {CORPUS_PATH}; run scripts/fetch_quran_data.py first", file=sys.stderr)
        sys.exit(1)
    build_index(CORPUS_PATH, OUT_PATH)
