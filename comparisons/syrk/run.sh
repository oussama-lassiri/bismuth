#!/usr/bin/env bash
# Run from the repository root with one logical CPU in the affinity mask.
set -euo pipefail
out=${1:?pass a fresh output directory}
: "${MKL_LIB:?LP64 oneMKL runtime}" "${OB_LIB:?LP64 OpenBLAS}" "${BLIS_LIB:?LP64 BLIS}"
[[ $(python3 -c 'import os; print(len(os.sched_getaffinity(0)))') == 1 ]] || exit 2
mkdir "$out"
driver=comparisons/syrk
export MKL_DYNAMIC=FALSE MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=LP64
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="$(dirname "$MKL_LIB"):$(dirname "$OB_LIB"):$(dirname "$BLIS_LIB"):${LD_LIBRARY_PATH-}"
flags=(--edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6)
echo "impl,n,k,type,peak,retained" > "$out/heap.csv"
for impl in interim base candidate ob mkl blis; do
    dir="$out/$impl"
    mkdir "$dir"
    case "$impl" in
        ob) link=(--cfg vendor -C "link-arg=$OB_LIB");;
        mkl) link=(--cfg vendor -C "link-arg=$MKL_LIB");;
        blis) link=(--cfg vendor -C "link-arg=$BLIS_LIB");;
        *)
            src=src/lib.rs
            if [[ $impl != candidate ]]; then
                rev=70c5539480748942b222cc2d9131a182a5d640c7
                if [[ $impl == interim ]]; then rev=0267ec7253af29c5de9ad895e48594595a38cc8a; fi
                git archive "$rev" src | tar -x -C "$dir"
                src="$dir/src/lib.rs"
            fi
            rustc "${flags[@]}" --crate-name bismuth --crate-type rlib "$src" -o "$dir/libbismuth.rlib"
            link=(--extern "bismuth=$dir/libbismuth.rlib")
            rustc "${flags[@]}" "${link[@]}" "$driver/heap.rs" -o "$dir/bench_openblas"
            for pair in "103 103" "128 128" "177 192" "255 384"; do
                for ty in 64 32; do
                    printf '%s,' "$impl" >> "$out/heap.csv"
                    "$dir/bench_openblas" $pair "$ty" >> "$out/heap.csv"
                done
            done
            ;;
    esac
    rustc "${flags[@]}" "${link[@]}" "$driver/bench_openblas.rs" -o "$dir/bench_openblas"
done
sha256sum "$out"/*/bench_openblas "$driver"/*.rs "$OB_LIB" "$MKL_LIB" "$BLIS_LIB" > "$out/inputs.sha256"
echo "pass,impl,suite,type,n,k,flags,pad,error,ns1,ns2,ns3,ns4,ns5,ns6,ns7,ns8,ns9,ns10,ns11,ns12" > "$out/raw.csv"
for pass in a b; do
    order=(interim base candidate ob mkl blis)
    if [[ $pass == b ]]; then order=(blis mkl ob candidate base interim); fi
    for impl in "${order[@]}"; do
        for suite in square random edges; do
            "$out/$impl/bench_openblas" "$suite" | sed "1d;s/^/$pass,$impl,$suite,/" >> "$out/raw.csv"
        done
    done
done
head -1 "$out/raw.csv" > "$out/recheck.csv"
for pass in c d e f; do
    order=(candidate interim base)
    if [[ $pass == d || $pass == f ]]; then order=(base interim candidate); fi
    for impl in "${order[@]}"; do
        "$out/$impl/bench_openblas" edges | sed "1d;s/^/$pass,$impl,edges,/" >> "$out/recheck.csv"
    done
done
python3 -I "$driver/report.py" "$out/raw.csv" > "$out/scores.csv"
