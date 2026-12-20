#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
source_dir="$QUDA_BUILD/../quda"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$(cat QUDA_REVISION)"
changes=$(git -C "$source_dir" status --porcelain --untracked-files=all)
test -z "$changes" || { echo 'QUDA source tree changed'; exit 1; }
grep -Fx 'QUDA_GPU_ARCH:STRING=sm_80' "$QUDA_BUILD/CMakeCache.txt"
mkdir bin
rustc --version
nvcc --version
"$CXX" --version
rustc -O --edition 2021 --crate-name bismuth --crate-type rlib bismuth/src/lib.rs -o bin/libbismuth.rlib
rust=(rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib)
"${rust[@]}" base/fields.rs -o bin/fields
"${rust[@]}" basis.rs -o bin/basis
"${rust[@]}" --cfg bi --crate-type staticlib base/bridge.rs -o bin/bi.a
"$CXX" -O3 -std=c++17 compare.cpp -o bin/bench_openblas_compare
python3 prepare.py
sed -n '/^#include <filesystem>/,/^}/p' base/bench_openblas.cpp > bin/library_check.hpp
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin device.cu -lcublas -o bin/lib269_clean.so
bash duet-src/engine.sh
bash replay-src/compile-roots.sh
"$CXX" -std=c++17 replay-src/test_roots.cpp bin/replay/roots.o -o bin/test_roots
bin/test_roots
bash replay-src/engine.sh
bash slice_build.sh
case "${1:-cluster}" in
    local) bin/fields local; bin/basis 16; bin/basis 8
           sha256sum -c local.sha256; fixtures=(0x526600 0x526622 basis8 basis16);;
    cluster) bin/fields; bin/basis 24
             sha256sum -c original.sha256; fixtures=(0x526601 basis24);;
    *) exit 2;;
esac
find bin -type f -print0 | sort -z | xargs -0 sha256sum > build.sha256
sha256sum "${fixtures[@]}" "$QUDA_BUILD"/{lib/libquda.so,tests/libquda_test.so,CMakeCache.txt,tests/CMakeFiles/invert_test.dir/{flags.make,link.txt}} >>build.sha256
echo 'PREP PASS'
