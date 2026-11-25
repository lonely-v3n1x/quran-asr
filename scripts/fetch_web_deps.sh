#!/usr/bin/env bash
# Stage ONNX Runtime Web assets into web/vendor/ for 100% offline browser execution.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/web/vendor"
mkdir -p "$VENDOR"

ORT_WEB_VERSION="${ORT_WEB_VERSION:-1.22.0}"
BASE_URL="https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_WEB_VERSION}/dist"

for f in ort.wasm.min.mjs ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  if [ ! -f "$VENDOR/$f" ]; then
    echo "fetching $f (onnxruntime-web@${ORT_WEB_VERSION})..."
    curl -fsSL "${BASE_URL}/${f}" -o "$VENDOR/$f"
  else
    echo "$f present, skipping"
  fi
done

echo "Web vendor assets ready in $VENDOR"
