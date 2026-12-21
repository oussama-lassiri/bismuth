#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
test "$(git -C "$QUDA_BUILD/../quda" rev-parse HEAD)" = c1224c5881a3cd947952de7ebf817319b9a6af61
grep -Fx 'QUDA_GPU_ARCH:STRING=sm_80' "$QUDA_BUILD/CMakeCache.txt"
mkdir bin
rustc --version
nvcc --version
"$CXX" --version
rustc -O --edition 2021 --crate-name bismuth --crate-type rlib bismuth/src/lib.rs -o bin/libbismuth.rlib
rust=(rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib)
"${rust[@]}" base/fields.rs -o bin/fields
"${rust[@]}" basis.rs -o bin/basis
for mode in bi quda; do
    "${rust[@]}" --cfg "$mode" --crate-type staticlib base/bridge.rs -o bin/"$mode".a
done
"$CXX" -O3 -std=c++17 compare.cpp -o bin/bench_openblas_compare
bash compile.sh
python3 base/link.py "$QUDA_BUILD"
bash slice_build.sh
bin/fields
bin/basis 8
bin/basis 24
sha256sum bin/* 0x52660? basis8 basis24 "$QUDA_BUILD"/{lib/libquda.so,tests/libquda_test.so,CMakeCache.txt,tests/CMakeFiles/invert_test.dir/{flags.make,link.txt}} > build.sha256
echo 'PREP PASS'
