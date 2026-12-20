#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
mkdir -p bin/gcro
python3 -B "$src/gcro.py" "$1"
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/gcro -I"$src" device.cu -lcublas -l:liblapack.so.3 -o bin/gcro/lib269_clean.so
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" \
    "$src/bench_openblas.cpp" bin/bi.a -Lbin/gcro -l269_clean -L"$EBROOTCUDA/lib64" \
    -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_block
if [[ ${2:-} == fp32 ]]; then
    mkdir -p bin/gcro32
    nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -DGCRO_FP32 -Xcompiler -fPIC --shared \
        -Ibismuth/gpu -Ibin/gcro -I"$src" device.cu -lcublas -l:liblapack.so.3 -o bin/gcro32/lib269_clean.so
fi
