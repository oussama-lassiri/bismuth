#!/bin/bash
# Local fault injection only; never used by the measured trials.
set -euo pipefail
ulimit -c 0
mkdir -p bin/forced
sed '/^#include "teacher.inc"/i\        if(replaying && restarts==2){rc=1;goto cleanup;}' bin/replay/clean.inc > bin/forced/clean.inc
grep -q 'if(replaying && restarts==2)' bin/forced/clean.inc
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/forced -Ibin/replay -Iduet-src -Ireplay-src -DLEARNED device.cu bin/replay/roots.o -lcublas -o bin/forced/lib269_clean.so
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" replay-src/bench_openblas_limits.cpp bin/bi.a -Lbin/replay -l269_clean -L"$EBROOTCUDA/lib64" -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_limits
for variant in replay forced; do
    args=()
    if test "$variant" = forced; then args=(inject); fi
    for degree in 6 12; do
        echo "Test $variant $degree"
        EXPECT_ENGINE="$PWD/bin/$variant/lib269_clean.so" LD_LIBRARY_PATH="$PWD/bin/$variant:$LD_LIBRARY_PATH" bin/bench_openblas_limits "$degree" "${args[@]}"
    done
done
