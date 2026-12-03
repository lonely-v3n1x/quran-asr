#!/usr/bin/env bash
# Golden gate: the 8 s Al-Fātiḥah clip must decode to the committed transcript,
# byte-identical (VALIDATION.md §4.3: 192/192 frames, identical transcript).
#
# Needs: quran_asr built + models/ populated. Skips with exit 0 and a
# message when the model is absent, so CI without the 73 MB binary stays green.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BIN="$ROOT/quran_asr"
MODEL="$ROOT/models/zipformer_p_arabic_v3.1.int8.onnx"
CLIP="$ROOT/tests/data/fatiha8s.raw"
GOLDEN="$ROOT/tests/golden/expected_fatiha8s.txt"

for f in "$BIN" "$CLIP" "$GOLDEN"; do
  if [ ! -e "$f" ]; then
    echo "SKIP: missing $f"
    exit 0
  fi
done

if [ ! -f "$MODEL" ]; then
  if [ -f "$HOME/Downloads/zipformer_p_arabic_v3.1.int8.onnx" ]; then
    MODEL="$HOME/Downloads/zipformer_p_arabic_v3.1.int8.onnx"
  else
    echo "SKIP: model not found (run scripts/fetch_models.sh)"
    exit 0
  fi
fi

err_file="$(mktemp)"
trap 'rm -f "$err_file"' EXIT

set +e
out="$(QURAN_ASR_MODEL="$MODEL" "$BIN" --file "$CLIP" 2>"$err_file")"
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
  echo "FAIL: quran_asr exited with code $rc"
  cat "$err_file" >&2
  exit "$rc"
fi

actual="$(printf '%s\n' "$out" | sed -n 's/^TRANSCRIPT: //p')"
expected="$(cat "$GOLDEN")"

if [ "$actual" != "$expected" ]; then
  echo "FAIL: transcript differs from golden"
  echo "expected: $expected"
  echo "actual  : $actual"
  exit 1
fi

echo "PASS: transcript byte-identical to golden ($(printf %s "$actual" | wc -m) chars)"
