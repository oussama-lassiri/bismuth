#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
test ! -e reverse.log && test ! -e start7.block && test ! -e start8.block || exit 1
export LD_LIBRARY_PATH="$PWD/bin/crest:$PWD/bin:${LD_LIBRARY_PATH:-/usr/lib}"
export EXPECT_ENGINE="$PWD/bin/crest/lib269_clean.so"
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared projection.cu -lcublas -o bin/libprojection.so
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" \
    "$src/bench_openblas_reverse.cpp" bin/bi.a -Lbin/crest -l269_clean -Lbin -lprojection \
    -L"$EBROOTCUDA/lib64" -lcudart -lcublas -l:libcrypto.so.3 -ldl -o bin/bench_openblas_reverse
taskset -c 0-15 bin/bench_openblas_reverse > reverse.log 2>&1 || { tail -5 reverse.log; exit 1; }
grep '^SLICE' reverse.log
sha256sum basis8 0x526600 start{7,8}.block > blocks.sha256
