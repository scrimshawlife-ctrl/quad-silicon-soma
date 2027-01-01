#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ARCH="${CUDA_ARCH:-sm_120}"
OUT="$DIR/libdense_rolm_cuda.so"

echo "Building $OUT with $NVCC (-arch=$ARCH)..."
"$NVCC" -O3 -std=c++17 -arch="$ARCH" --shared -Xcompiler -fPIC \
    "$DIR/dense_rolm_cuda.cu" -lcublas -o "$OUT"
echo "Built: $OUT"
