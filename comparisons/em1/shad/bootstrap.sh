#!/bin/bash
# Local benchmark-only build in a NEW directory; never submits cluster jobs.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
archive=$(realpath "${1:?provide pleiades-gpu271.tar.gz}")
echo "13f43f1047df745a4a2380d2884ef345ba9d75a6680f323be00032f998d1a39e  $archive" | sha256sum -c
export EBROOTCUDA=${EBROOTCUDA:-/usr} CXX=${CXX:-g++-12} PYTHONDONTWRITEBYTECODE=1
mkdir "${2:?provide a new work directory}"
cd "$2"
tar -xzf "$archive"
cd gpu271
sha256sum --quiet -c SHA256SUMS
mkdir bin
python3 -c 'import numpy,scipy'
rustc -O --edition 2021 --crate-name bismuth --crate-type rlib bismuth/src/lib.rs -o bin/libbismuth.rlib
rust=(rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib)
"${rust[@]}" --cfg bi --crate-type staticlib base/bridge.rs -o bin/bi.a
sed 's/0x526608/0x526601/g; s/, (24, 0x526609)//' base/fields.rs > fields.rs
"${rust[@]}" fields.rs -o bin/fields
bin/fields
sha256sum 0x526600 0x526601
python3 prepare.py
sed -n '/^#include <filesystem>/,/^}/p' base/bench_openblas.cpp > bin/library_check.hpp
bash make_variant.sh shift
cp bin/shift/clean.inc bin/pair.inc
echo "beb9fb5b7e064a4d13e1edae61bfde2722e6926198965c4411284608b199a0d0  bin/pair.inc" | sha256sum -c
bash compile271.sh crest
"$CXX" -O3 -std=c++17 -fopenmp -Ibase -Ibin -I"$EBROOTCUDA/include" bench_openblas.cpp \
    bin/bi.a -Lbin/shift -l269_clean -L"$EBROOTCUDA/lib64" -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_clean
bash "$src/pam.sh" pam
bash "$src/pam.sh" pam-os
unset SHAD_FLAGS
bash "$src/compile.sh"
bash "$src/link.sh"
mkdir -p fp64/bin
cd fp64
for f in 0x526600 0x526601 device.cu fold.cuh layout.cuh gpu_engine.hpp bismuth base; do ln -s "../$f" .; done
for f in pair.inc bi.a library_check.hpp; do ln -s "../../bin/$f" bin/; done
export SHAD_FLAGS=-DSHAD_FP64
bash "$src/compile.sh"
bash "$src/link.sh"
echo "Local build complete: $(dirname "$PWD")"
