#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
rustc --edition 2021 --crate-type lib -O -Cpanic=abort --emit=obj "$src/policy.rs" -o bin/policy.o
"$CXX" ${SHAD_FLAGS:-} -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" \
    "$src/bench_openblas.cpp" bin/policy.o bin/bi.a -Lbin/shad -lshad -L"$EBROOTCUDA/lib64" \
    -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_shad
