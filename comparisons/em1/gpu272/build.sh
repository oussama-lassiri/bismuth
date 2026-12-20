#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
for kind in leja three;do
    python3 -B "$src/cheb.py" "$kind"
    nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/"$kind" device.cu -lcublas -o bin/"$kind"/lib269_clean.so
done
