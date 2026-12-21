#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
source_dir="$QUDA_BUILD/../quda"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$(cat QUDA_REVISION)"
changes=$(git -C "$source_dir" status --porcelain --untracked-files=all)
test -z "$changes" || { echo 'QUDA source tree changed'; exit 1; }
while read -r entry; do
    grep -Fx "$entry" "$QUDA_BUILD/CMakeCache.txt"
done <<'REQUIRED'
CMAKE_BUILD_TYPE:STRING=Release
QUDA_GPU_ARCH:STRING=sm_80
QUDA_MULTIGRID:BOOL=ON
QUDA_MPI:BOOL=ON
QUDA_INTERFACE_OPENQCD:BOOL=ON
QUDA_ENABLE_MMA:BOOL=ON
QUDA_PRECISION:STRING=14
QUDA_RECONSTRUCT:STRING=7
QUDA_MAX_MULTI_RHS:STRING=16
QUDA_MULTIGRID_MRHS_LIST:STRING=16
QUDA_MULTIGRID_NVEC_LIST:STRING=6,24,32
QUDA_DIRAC_CLOVER:BOOL=ON
QUDA_DIRAC_WILSON:BOOL=ON
REQUIRED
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
    local) n=8; bin/fields local;;
    cluster) n=24; bin/fields;;
    *) exit 2;;
esac
bin/basis "$n"
sha256sum --quiet -c "inputs$n.sha256"
mkdir provenance
cp "$QUDA_BUILD"/{CMakeCache.txt,tests/CMakeFiles/invert_test.dir/{flags.make,link.txt}} provenance/
find bin provenance -type f -print0 | sort -z | xargs -0 sha256sum > build.sha256
sha256sum "$QUDA_BUILD"/{lib/libquda.so,tests/libquda_test.so} >>build.sha256
echo 'PREP PASS'
