#!/bin/bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
mkdir bin
python3 "$kit/schedule.py" "$kit/A100-schedule.csv"
test "$(git -C "$QUDA_BUILD/../quda" rev-parse HEAD)" = c1224c5881a3cd947952de7ebf817319b9a6af61
grep -Fx 'QUDA_GPU_ARCH:STRING=sm_80' "$QUDA_BUILD/CMakeCache.txt"
rustc --version
nvcc --version
"$CXX" --version
set -x
rustc -O --edition 2021 --crate-name bismuth --crate-type rlib bismuth/src/lib.rs -o bin/libbismuth.rlib
rust=(rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib)
"${rust[@]}" "$kit/fields.rs" -o bin/fields
bin/fields
test "$(sha256sum 0x52660[12] | cut -d' ' -f1 | sort -u | wc -l)" = 2
for mode in bi quda; do
    "${rust[@]}" --cfg "$mode" --crate-type staticlib "$kit/bridge.rs" -o bin/"$mode".a
done
python3 "$kit/instrument.py" bismuth/gpu/dirac_gpu.cu bin/timed.cu
for kind in clean timed; do
    flags=()
    src=bismuth/gpu/dirac_gpu.cu
    if test "$kind" = timed; then
        flags=(-DTIMED)
        src=bin/timed.cu
    fi
    nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared \
        -Ibismuth/gpu "$src" -lcublas -o bin/lib"$kind".so
    "$CXX" -std=c++17 -O3 -fopenmp -I"$EBROOTCUDA/include" "${flags[@]}" \
        "$kit/bench_openblas.cpp" bin/bi.a -Lbin -l"$kind" -L"$EBROOTCUDA/lib64" \
        -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_"$kind"
done
python3 "$kit/link.py" "$QUDA_BUILD"
sha256sum bin/* 0x52660? "$QUDA_BUILD"/{lib/libquda.so,tests/libquda_test.so,CMakeCache.txt,tests/CMakeFiles/invert_test.dir/{flags.make,link.txt}} > build.sha256
