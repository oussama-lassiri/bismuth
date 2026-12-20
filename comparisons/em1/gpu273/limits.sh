#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
export LD_LIBRARY_PATH="$PWD/bin/flow:${LD_LIBRARY_PATH:-/usr/lib}"
export EXPECT_ENGINE="$PWD/bin/flow/lib269_clean.so"
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" \
    "$src/bench_openblas_limits.cpp" bin/bi.a -Lbin/flow -l269_clean \
    -L"$EBROOTCUDA/lib64" -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_limits
ulimit -c 0
taskset -c 0-15 bin/bench_openblas_limits
