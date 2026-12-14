#!/bin/bash
set -eu
out=$1
for tag in proof base interim mkl ob; do
    mkdir -p "$out/$tag"
    case $tag in
        ob) opts=(--cfg vendor -L "$OPENBLAS_LIB_DIR" -l openblas);;
        mkl) opts=(--cfg vendor -L "$MKL_DIR" -l mkl_rt);;
        *) opts=(--extern bismuth="$out/../lib$tag.rlib");;
    esac
    rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 \
      "${opts[@]}" comparisons/projection/bench_openblas.rs -o "$out/$tag/bench_openblas"
done
