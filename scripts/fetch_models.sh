#!/usr/bin/env bash
# Put the ASR model + token vocabulary into models/.
#
# The 73 MB int8 zipformer is not committed. This script:
#   1. copies from a local path if one is given / found, else
#   2. downloads from $MODEL_URL (set it to your own mirror).
#
# Usage:
#   ./scripts/fetch_models.sh                       # auto-detect local copy
#   ./scripts/fetch_models.sh /path/to/model.onnx /path/to/tokens.txt
#   MODEL_URL=https://… ./scripts/fetch_models.sh   # download
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/models"
mkdir -p "$DEST"

MODEL_NAME="zipformer_p_arabic_v3.1.int8.onnx"
TOKENS_NAME="tokens.txt"

copy_or_download() {
  local src="$1" name="$2"
  if [ -n "$src" ] && [ -f "$src" ]; then
    cp -f "$src" "$DEST/$name"
    echo "copied $name"
    return 0
  fi
  return 1
}

# 1. Explicit arguments
if [ "${1:-}" ] && [ "${2:-}" ]; then
  copy_or_download "$1" "$MODEL_NAME"
  copy_or_download "$2" "$TOKENS_NAME"
else
  # 2. Auto-detect the usual local locations
  for base in "$ROOT/models" "$HOME/Downloads" "$HOME/models"; do
    copy_or_download "$base/$MODEL_NAME" "$MODEL_NAME" || true
    copy_or_download "$base/$TOKENS_NAME" "$TOKENS_NAME" || true
  done
fi

# 3. Download if still missing
if [ ! -f "$DEST/$MODEL_NAME" ] && [ -n "${MODEL_URL:-}" ]; then
  echo "downloading model from MODEL_URL…"
  curl -fL "$MODEL_URL" -o "$DEST/$MODEL_NAME"
fi

if [ ! -f "$DEST/$MODEL_NAME" ]; then
  echo "WARNING: $DEST/$MODEL_NAME is missing."
  echo "Pass it explicitly or set MODEL_URL, e.g.:"
  echo "  MODEL_URL=https://example.com/$MODEL_NAME ./scripts/fetch_models.sh"
fi
if [ ! -f "$DEST/$TOKENS_NAME" ]; then
  echo "WARNING: $DEST/$TOKENS_NAME is missing (it is normally committed)."
fi

ls -lh "$DEST"