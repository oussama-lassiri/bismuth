#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
mkdir -p bin/shad
python3 "$src/generate.py"
nvcc -ccbin "$CXX" ${SHAD_FLAGS:-} -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/shad -I"$src" device.cu -lcublas -o bin/shad/libshad.so
