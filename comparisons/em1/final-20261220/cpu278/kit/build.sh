#!/bin/bash
# usage: build.sh OUTDIR [driver]
set -eu
KIT=$(cd "$(dirname "$0")" && pwd); SRC=${2:-$KIT/../src}

mkdir -p "$1"
rustc --edition 2021 --crate-name bismuth --crate-type rlib -C opt-level=3 -A dead_code $SRC/lib.rs -o "$1/libbismuth.rlib"
rustc --edition 2021 -C opt-level=3 --extern bismuth="$1/libbismuth.rlib" "$KIT/bench_openblas.rs" -o "$1/bench_openblas"
