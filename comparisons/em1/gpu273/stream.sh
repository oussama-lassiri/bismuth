#!/bin/bash
# Non-scored full-size audit on a card without space for the resident basis.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
test ! -e stream
mkdir stream
# Reuse the kit's GPU projection and indexing. Only stage one 132,710,400 byte
# time slice at a time; block before the next overwrite on the default stream.
sed -e 's/auto src = basis + size_t(t) \* v \* 6 \* 200;/auto src = basis;/' \
    -e 's/double \*basis, double \*gather, double \*out)/double *basis, double *gather, double *out, double *stage)/' \
    -e '/auto a = (cuDoubleComplex \*)basis/c\        ensure(cudaMemcpy(stage,basis+size_t(t)*v*6*200,size_t(v)*6*200*8,cudaMemcpyHostToDevice)==cudaSuccess);\n        auto a = (cuDoubleComplex *)stage;' \
    projection.cu > stream/window.cu
grep -Fq 'auto src = basis;' stream/window.cu
grep -Fq 'auto a = (cuDoubleComplex *)stage;' stream/window.cu
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared stream/window.cu -lcublas -o stream/libwindow.so
"$CXX" -O3 -std=c++17 -fopenmp -I. -Ibase -Ibin -I"$EBROOTCUDA/include" \
    "$src/bench_openblas_window.cpp" bin/bi.a -Lbin/crest -l269_clean -Lstream -lwindow \
    -L"$EBROOTCUDA/lib64" -lcudart -lcublas -l:libcrypto.so.3 -ldl -o stream/bench_openblas_window
ulimit -c 0
for arm in flow crest; do
    EXPECT_ENGINE=$PWD/bin/$arm/lib269_clean.so LD_LIBRARY_PATH=$PWD/bin/$arm:$PWD/stream:${LD_LIBRARY_PATH:-} \
      taskset -c 0-15 stream/bench_openblas_window stream/$arm.table > stream/$arm.log 2>&1 || { tail -5 stream/$arm.log;exit 1; }
    tail -1 stream/$arm.log
done
bin/bench_openblas_compare 48 stream/crest.table stream/flow.table |tee stream/disagreement.txt
sha256sum basis24 0x52660b stream/*.table >stream/tables.sha256
