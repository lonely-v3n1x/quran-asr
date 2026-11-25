#!/usr/bin/env bash
# Fetch the third-party trees that are not committed to this repository.
# Run once after cloning:   ./scripts/fetch_deps.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ORT_VERSION="${ORT_VERSION:-1.22.0}"

# --- miniaudio (single-header audio capture + WAV decoding) ---------------
if [ ! -d miniaudio-master ]; then
  echo "cloning miniaudio…"
  git clone --depth 1 https://github.com/mackron/miniaudio.git miniaudio-master
else
  echo "miniaudio present, skipping"
fi

# --- ONNX Runtime prebuilt (headers + libonnxruntime.so) ------------------
if [ ! -f onnxruntime-dist/lib/libonnxruntime.so ]; then
  echo "downloading ONNX Runtime ${ORT_VERSION}…"
  mkdir -p onnxruntime-dist
  tmp="$(mktemp -d)"
  curl -fsSL \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    | tar -xz -C "$tmp"
  cp -r "$tmp"/onnxruntime-linux-x64-"${ORT_VERSION}"/* onnxruntime-dist/
  rm -rf "$tmp"
else
  echo "onnxruntime-dist present, skipping"
fi

echo
echo "Deps ready. Next:"
echo "  ./scripts/fetch_models.sh     # copy/download the ASR model"
echo "  make                          # build libquran_asr.{a,so} + quran_asr CLI"
echo "  make test                     # unit + fbank golden (no model needed)"
echo "  make golden                   # transcript gate (needs model)"
