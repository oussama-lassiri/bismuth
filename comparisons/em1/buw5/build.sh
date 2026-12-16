#!/bin/bash
set -eu
test "$(rustc -Vv)" = "$(python3 -B -c 'from review import RUSTC; print(RUSTC,end="")')" || { echo "Require the pinned Linux x86-64 Rust 1.100.1 build"; exit 1; }
sha256sum -c BUILD_SOURCES.sha256
mkdir build
python3 instrument.py previous build/profile
opts=(--edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6)
for tag in integrated previous candidate prior profile related stream; do
  mkdir -p build/"$tag"
  path=$tag
  if [ "$tag" = profile ]; then path=build/profile; fi
  rustc "${opts[@]}" --crate-type rlib --crate-name bismuth "$path/src/lib.rs" -o "build/$tag/libbismuth.rlib"
  rustc "${opts[@]}" --extern "bismuth=build/$tag/libbismuth.rlib" -C target-feature=+avx2,+fma bench_openblas.rs -o "build/$tag/bench_openblas"
done
sha256sum build/*/bench_openblas >build/binaries.sha256
