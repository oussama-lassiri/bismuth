#!/bin/bash
set -euo pipefail
python3 accelerate.py "$1"
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/"$1" device.cu -lcublas -o bin/"$1"/lib269_clean.so
