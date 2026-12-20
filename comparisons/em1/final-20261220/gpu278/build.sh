#!/bin/bash
# build.sh cluster|local : programs, engines, fields, eigenvectors. Fails closed.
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
"${rust[@]}" laph/laph.rs -o bin/laph
rustc -O --edition 2021 laph/check_laph.rs -o bin/check_laph
"${rust[@]}" --cfg bi --crate-type staticlib base/bridge.rs -o bin/bi.a
"$CXX" -O3 -std=c++17 compare.cpp -o bin/bench_openblas_compare
python3 prepare.py
sed -n '/^#include <filesystem>/,/^}/p' base/bench_openblas.cpp > bin/library_check.hpp
nv=(nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Ibismuth/gpu -I.)
"${nv[@]}" -Xcompiler -fPIC --shared -Ibin device.cu -lcublas -o bin/lib269_clean.so
bash duet-src/engine.sh
mkdir bin/duet2 bin/profile2
"${nv[@]}" -Xcompiler -fPIC --shared -Ibin -Iengine engine/device2.cu -lcublas -o bin/duet2/lib269_clean.so
"${nv[@]}" -Xcompiler -fPIC --shared -Ibin -Iengine -DDUET_PROFILE engine/device2.cu -lcublas -o bin/profile2/lib269_clean.so
"${nv[@]}" -Xcompiler -fopenmp -Ibin/duet -Iduet-src -Iengine engine/hopbench.cu -lcublas -lgomp -o bin/bench_openblas_hop
bash slice_build.sh
bash inputs.sh "${1:-cluster}"
mkdir provenance
cp "$QUDA_BUILD"/{CMakeCache.txt,tests/CMakeFiles/invert_test.dir/{flags.make,link.txt}} provenance/
find bin provenance -type f -print0 | sort -z | xargs -0 sha256sum > build.sha256
sha256sum "$QUDA_BUILD"/{lib/libquda.so,tests/libquda_test.so} >> build.sha256
echo 'PREP PASS'
