#!/usr/bin/env bash
# Run from the repository root with one logical CPU and the pinned Rust archives.
set -euo pipefail
out=${1:?fresh output directory}
[[ $(python3 -c 'import os; print(len(os.sched_getaffinity(0)))') == 1 ]] || exit 2
mkdir "$out"
export MKL_DYNAMIC=FALSE MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=LP64
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for lib in "$OPENBLAS" "$OB34" "$BLIS" "$MKL" "$BLASFEO"; do
    export LD_LIBRARY_PATH="$(dirname "$lib"):${LD_LIBRARY_PATH-}"
done
driver=comparisons/tri
flags=(--edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6)
for i in normal base interim ob ob34 blis mkl feo faer oxi; do
    dir="$out/$i"
    mkdir "$dir"
    case $i in
        ob) link=(--cfg vendor -C "link-arg=$OPENBLAS");;
        ob34) link=(--cfg vendor --cfg scipy -C "link-arg=$OB34");;
        blis) link=(--cfg vendor -C "link-arg=$BLIS");;
        mkl) link=(--cfg vendor -C "link-arg=$MKL");;
        feo) link=(--cfg vendor --cfg feo -C "link-arg=$BLASFEO");;
        faer) link=(--cfg rustpeer -L "dependency=$RLIBS" --extern "faer=$FAER");;
        oxi) link=(--cfg rustpeer --cfg oxi -L "dependency=$RLIBS"
                   --extern "oxiblas_blas=$OXBLAS" --extern "oxiblas_matrix=$OXMAT");;
        *)
            src=src/lib.rs
            if [[ $i != normal ]]; then
                rev=e7123240809ae46ea30b369ad5f04f90cb37d70a
                if [[ $i == interim ]]; then rev=0267ec7253af29c5de9ad895e48594595a38cc8a; fi
                git archive "$rev" src | tar -x -C "$dir"
                src="$dir/src/lib.rs"
            fi
            rustc "${flags[@]}" --crate-name bismuth --crate-type rlib "$src" -o "$dir/libbismuth.rlib"
            link=(--extern "bismuth=$dir/libbismuth.rlib");;
    esac
    rustc "${flags[@]}" "${link[@]}" "$driver/bench_openblas.rs" -o "$dir/bench_openblas"
    ldd "$dir/bench_openblas" > "$dir/ldd"
done
echo "impl,d,right,trans,pad,type,peak,retained" > "$out/heap.csv"
for i in normal base interim; do
    mkdir -p "$out/$i/heap"
    bin="$out/$i/heap/bench_openblas"
    rustc "${flags[@]}" --extern "bismuth=$out/$i/libbismuth.rlib" comparisons/tri/heap.rs -o "$bin"
    for d in 31 256 1031; do for side in L R; do for tr in N T; do
        for pad in 0 5; do for ty in 32 64; do
            printf '%s,' "$i" >> "$out/heap.csv"
            "$bin" "$d" "$side" "$tr" "$pad" "$ty" >> "$out/heap.csv"
        done; done
    done; done; done
done
for seed in 4123 643601 519259; do
    for p in a b c d; do
        file="$out/$seed-$p.csv"
        echo 'impl,type,index,d,rhs,flags,pad,alpha,residual,hash,first_ns,ns1,ns2,ns3,ns4,ns5,ns6,ns7,ns8,ns9' > "$file"
        order=(base normal interim ob ob34 blis mkl feo faer oxi ob_sv ob34_sv blis_sv mkl_sv)
        if [[ $p == b || $p == d ]]; then order=(mkl_sv blis_sv ob34_sv ob_sv oxi faer feo mkl blis ob34 ob interim normal base); fi
        for impl in "${order[@]}"; do
            "$out/${impl%_sv}/bench_openblas" "$seed" "${impl##*_}" | sed "s/^/$impl,/" >> "$file"
        done
    done
done
(
    cd "$out"
for seed in 4123 643601 519259; do
  for p in e f g h; do
    file="$seed-$p.csv"
    head -1 "$seed-a.csv" > "$file"
    order="interim base normal"
    if [[ $p == f || $p == h ]]; then order="normal base interim"; fi
    for i in $order; do
        "$i/bench_openblas" "$seed" | sed "s/^/$i,/" >> "$file"
    done
  done
done
)
{
    (cd "$out"; sha256sum */bench_openblas */libbismuth.rlib */heap/bench_openblas)
    sha256sum "$driver"/{heap,bench_openblas,rust}.rs comparisons/syrk/heap.rs comparisons/Cargo.lock
    sha256sum "$OPENBLAS" "$OB34" "$BLIS" "$MKL" "$BLASFEO" "$FAER" "$OXBLAS" "$OXMAT" | sed 's| .*/|  |'
} > "$out/inputs.sha256"
(
    cd "$out"
    for p in a b c d; do python3 -m zipfile -c "$p.zip" *-"$p".csv; done
    python3 -m zipfile -c efgh.zip *-[efgh].csv
)
python3 -I "$driver/report.py" "$out" > "$out/scores.csv"
