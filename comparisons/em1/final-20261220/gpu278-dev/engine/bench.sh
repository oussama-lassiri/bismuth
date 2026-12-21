#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../dev/env.sh
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fopenmp -I../kit/bismuth/gpu -I../kit/bin/pilot -I../kit/duet-src -I../kit -I. -DDUET_PILOT hopbench.cu -lcublas -lgomp -o hopbench "$@"
