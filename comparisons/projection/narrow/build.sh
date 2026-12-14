#!/bin/bash
set -eu
out=$1
for tag in candidate proof interim mkl ob blis; do
    mkdir -p "$out/$tag"
    case $tag in
        ob) opts=(--cfg vendor -L "$OPENBLAS_LIB_DIR" -l openblas);;
        mkl) opts=(--cfg vendor -L "$MKL_DIR" -l mkl_rt);;
        blis) opts=(--cfg vendor -L "$BLIS_DIR" -l blis);;
        *) opts=(--extern bismuth="$out/../lib$tag.rlib");;
    esac
    rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 \
      "${opts[@]}" comparisons/projection/bench_openblas.rs -o "$out/$tag/bench_openblas"
done
