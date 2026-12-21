#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
mkdir -p bin
python3 prepare.py
sed -n '/^#include <filesystem>/,/^}/p' base/bench_openblas.cpp > bin/library_check.hpp
for kind in clean profile; do
    flags=()
    if test "$kind" = profile; then flags=(-DPROFILE); fi
    nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared \
        -Ibismuth/gpu -Ibin "${flags[@]}" device.cu -lcublas -o bin/lib269_"$kind".so
    "$CXX" -O3 -std=c++17 -fopenmp -Ibase -Ibin -I"$EBROOTCUDA/include" "${flags[@]}" \
        bench_openblas.cpp bin/bi.a -Lbin -l269_"$kind" -L"$EBROOTCUDA/lib64" \
        -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_"$kind"
done
