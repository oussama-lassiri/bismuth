#!/bin/bash
# Optional full-volume functional check, not a timed comparison.
set -euo pipefail
ulimit -c 0
sha256sum -c original.sha256
export EXPECT_ENGINE="$PWD/bin/replay/lib269_clean.so"
export LD_LIBRARY_PATH="$PWD/bin/replay:$LD_LIBRARY_PATH"
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" replay-src/bench_openblas_transfer.cpp bin/bi.a -Lbin/replay -l269_clean -L"$EBROOTCUDA/lib64" -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_transfer
bin/bench_openblas_transfer
