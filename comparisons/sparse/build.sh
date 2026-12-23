#!/usr/bin/env bash
# build.sh <AMGCL checkout> <output directory>: builds the three programs. Boost is not needed.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
amgcl=$(realpath -- "$1"); mkdir -p -- "$2"; out=$(realpath -- "$2")
cargo build --release --locked --offline --manifest-path "$here/../../core/Cargo.toml" --target-dir "$out/target"
rustc --edition 2021 -O "$here/bismuth.rs" --extern "bismuth=$out/target/release/libbismuth.rlib" -L "$out/target/release/deps" -o "$out/bismuth"
flags=(-std=c++17 -O3 -march=native -fopenmp -DAMGCL_NO_BOOST "-I$amgcl")
g++ "${flags[@]}" "$here/amgcl.cpp" -o "$out/amgcl" & g++ "${flags[@]}" "$here/pardiso.cpp" -ldl -o "$out/pardiso" & wait -n; wait -n
