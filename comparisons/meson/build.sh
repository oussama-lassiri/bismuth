#!/bin/bash
# Run in a checkout of the candidate. Pass tag, source tree and output root.
set -eu
tag=$1 src=$2 out=$3
mkdir -p "$out/$tag"
flags=(--edition 2021 -C opt-level=3 -C codegen-units=1 -C llvm-args=-align-all-functions=6)
main=comparisons/meson/bench_openblas.rs
extra=()
case $tag in
    ob) extra=(--cfg vendor -L "$OPENBLAS_LIB_DIR" -l openblas);;
    mkl) extra=(--cfg vendor -L "$MKL_DIR" -l mkl_rt);;
    *) rustc "${flags[@]}" --crate-name bismuth --crate-type rlib "$src/src/lib.rs" -o "$out/lib$tag.rlib";;
esac
lib=$tag
case $tag in
    ob|mkl) lib=base;;
    interim)
        # Interim predates the low-memory API.
        sed s/meson_correlators_low_memory/meson_correlators/g src/bin/bench/meson.rs >"$out/replay.rs"
        printf '%s\n' 'mod replay;' 'fn main(){ replay::run(&std::env::args().skip(1).collect::<Vec<_>>()) }' >"$out/interim.rs"
        main="$out/interim.rs";;
esac
rustc "${flags[@]}" --extern bismuth="$out/lib$lib.rlib" "${extra[@]}" "$main" -o "$out/$tag/bench_openblas"
