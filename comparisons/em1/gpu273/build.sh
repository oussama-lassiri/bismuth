#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
python3 -B "$src/generate.py" "$1"
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/"$1" -I"$src" device.cu -lcublas -o bin/"$1"/lib269_clean.so
