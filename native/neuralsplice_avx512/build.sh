#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC="${CC:-gcc}"
OUT="$DIR/libneuralsplice_avx512.so"

# Detect AVX-512 support for portable CI builds vs Zen 5 native builds.
if grep -q avx512f /proc/cpuinfo 2>/dev/null; then
  FLAGS="-O3 -march=native -mavx512f -fno-math-errno -funroll-loops"
  if grep -q avx512_bf16 /proc/cpuinfo 2>/dev/null; then
    FLAGS="$FLAGS -mavx512bf16"
  fi
  if grep -q avx512_vnni /proc/cpuinfo 2>/dev/null; then
    FLAGS="$FLAGS -mavx512vnni -mavx512bw"
  fi
else
  FLAGS="-O3 -march=x86-64"
fi

echo "Building $OUT with: $CC $FLAGS"
$CC $FLAGS -shared -fPIC -pthread -std=c11 -o "$OUT" "$DIR/neuralsplice_avx512.c"
echo "Built: $OUT"
