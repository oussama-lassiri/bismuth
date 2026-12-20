#!/bin/bash
# Rebuild only private Bismuth arms from the verified cluster kit.
# Usage: bash src/local.sh pleiades-gpu273.tar.gz NEW_DIRECTORY
set -euo pipefail
src=$(realpath "$(dirname "$0")")
archive=$(realpath "$1")
mkdir "$2"
cd "$2"
tar -xzf "$archive"
cd gpu273
sha256sum --quiet -c SHA256SUMS
export EBROOTCUDA=${EBROOTCUDA:-/usr} CXX=${CXX:-g++-12}
export EXPECT_CXX=$("$CXX" -print-file-name=libstdc++.so.6)
export PYTHONDONTWRITEBYTECODE=1 OMP_THREAD_LIMIT=16 OMP_DYNAMIC=false
mkdir bin
rustc -O --edition 2021 --crate-name bismuth --crate-type rlib bismuth/src/lib.rs -o bin/libbismuth.rlib
rust=(rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib)
"${rust[@]}" --cfg bi --crate-type staticlib base/bridge.rs -o bin/bi.a
"${rust[@]}" base/fields.rs -o bin/fields
"${rust[@]}" basis.rs -o bin/basis
"$CXX" -O3 -std=c++17 compare.cpp -o bin/bench_openblas_compare
python3 prepare.py
sed -n '/^#include <filesystem>/,/^}/p' base/bench_openblas.cpp > bin/library_check.hpp
bash make_variant.sh shift
bash compile271.sh crest
bash flow-src/build.sh flow
"$CXX" -O3 -std=c++17 -fopenmp -Ibase -Ibin -I"$EBROOTCUDA/include" bench_openblas.cpp \
    bin/bi.a -Lbin/shift -l269_clean -L"$EBROOTCUDA/lib64" -lcudart -l:libcrypto.so.3 -ldl -o bin/bench_openblas_clean
bin/fields tiny
bash "$src/fields.sh"
bin/basis 24
echo "Ready for sequential tests: $PWD"
