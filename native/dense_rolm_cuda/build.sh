#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ARCH="${CUDA_ARCH:-sm_120}"
OUT="$DIR/libdense_rolm_cuda.so"
SRV_OUT="$DIR/dense_rolm_server"

echo "Building $OUT with $NVCC (-arch=$ARCH)..."
"$NVCC" -O3 -std=c++17 -arch="$ARCH" --shared -Xcompiler -fPIC \
    "$DIR/dense_rolm_cuda.cu" -lcublas -o "$OUT"
echo "Built: $OUT"

if command -v ftlc-cuda >/dev/null 2>&1; then
    echo "Building zero-Python static $SRV_OUT with ftlc-cuda (-arch=$ARCH)..."
    ftlc-cuda -O3 -std=c++17 -arch="$ARCH" \
        "$DIR/dense_rolm_server.cu" -lcublas -lpthread -o "$SRV_OUT"
else
    echo "Building zero-Python $SRV_OUT with $NVCC (-arch=$ARCH)..."
    "$NVCC" -O3 -std=c++17 -arch="$ARCH" \
        "$DIR/dense_rolm_server.cu" -lcublas -lpthread -o "$SRV_OUT"
fi
echo "Built: $SRV_OUT"
