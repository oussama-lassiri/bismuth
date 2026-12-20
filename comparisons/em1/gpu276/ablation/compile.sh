#!/bin/bash
set -euo pipefail
mkdir -p ab-bin
python3 -B ablation/overlay.py
"$CXX" -O3 -std=c++17 -Ibase -I"$QUDA_BUILD/../eigen" ablation/modes.cpp -o ab-bin/modes
"$CXX" -O3 -std=c++17 -fPIC -I"$QUDA_BUILD/../eigen" -c ablation/harmonic.cpp -o ab-bin/harmonic.o
"$CXX" -std=c++17 ablation/test_harmonic.cpp ab-bin/harmonic.o -o ab-bin/test_harmonic
ab-bin/test_harmonic
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -I. -Ibismuth/gpu \
  -Iablation -Iab-bin -Ibin/replay -Iduet-src -Ireplay-src -DLEARNED ablation/probe.cu bin/replay/roots.o ab-bin/harmonic.o \
  -lcublas -o ab-bin/lib269_clean.so
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" \
  ablation/bench_openblas_probe.cpp bin/bi.a -Lab-bin -l269_clean -L"$EBROOTCUDA/lib64" \
  -lcudart -l:libcrypto.so.3 -ldl -o ab-bin/bench_openblas_probe
