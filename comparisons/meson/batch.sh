#!/bin/bash
# Reuse the exact rlibs built for single tables.
set -eu
out=$1
for tag in base fold par proof interim mkl ob; do
    mkdir -p "$out/batch/$tag"
    lib=$tag
    case $tag in
        ob) lib=base; extra=(--cfg vendor -L "$OPENBLAS_LIB_DIR" -l openblas);;
        mkl) lib=base; extra=(--cfg vendor -L "$MKL_DIR" -l mkl_rt);;
        interim) extra=(--cfg interim);;
        *) extra=();;
    esac
    rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 \
        --extern bismuth="$out/lib$lib.rlib" --cfg batch "${extra[@]}" \
        comparisons/meson/bench_openblas.rs -o "$out/batch/$tag/bench_openblas"
done
