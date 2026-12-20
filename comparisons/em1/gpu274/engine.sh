#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
dir=bin/duet; flags=()
if [[ ${1:-} == pilot ]]; then dir=bin/pilot; flags=(-DDUET_PILOT); fi
mkdir -p "$dir"
echo "211b49d5ed6bcbb59f2eca612812b4732d2bd8a88ed5c53c969b685c5356f06f  bin/clean.inc" | sha256sum -c
sed -e '/^\/\/ 100% COALESCED multi-RHS reduction/i#include "duet.cuh"' \
    -e '/^            CK_CLEAN(cudaMemcpyAsync(d_r0, d_r, nf\*4/i#include "cycle.cuh"' bin/clean.inc > "$dir/clean.inc"
for part in duet cycle; do test "$(grep -Fxc "#include \"$part.cuh\"" "$dir/clean.inc")" = 1; done
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu \
   -I"$dir" -I"$src" "${flags[@]}" device.cu -lcublas -o "$dir/lib269_clean.so"
