#!/usr/bin/env bash
# From the repository root, pinned to one logical CPU. Supply absolute library paths.
set -euo pipefail
out=${1:?fresh directory required}
[[ $(python3 -c 'import os; print(len(os.sched_getaffinity(0)))') == 1 ]] || exit 2
mkdir "$out"
export MKL_DYNAMIC=FALSE MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=LP64
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for lib in "$OPENBLAS" "$OB34" "$BLIS" "$MKL" "$BLASFEO"; do
    export LD_LIBRARY_PATH="$(dirname "$lib"):${LD_LIBRARY_PATH-}"
done
driver=comparisons/vector
flags=(--edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6)
echo "impl,n,k,ldc,type,peak,retained" > "$out/heap.csv"
for i in base candidate interim ob ob34 mkl blis feo eigen; do
    dir="$out/$i"
    mkdir "$dir"
    case $i in
        ob) link=(--cfg vendor -C "link-arg=$OPENBLAS");;
        ob34) link=(--cfg vendor --cfg scipy -C "link-arg=$OB34");;
        blis) link=(--cfg vendor -C "link-arg=$BLIS");;
        mkl) link=(--cfg vendor -C "link-arg=$MKL");;
        feo) link=(--cfg vendor --cfg blasfeo -C "link-arg=$BLASFEO");;
        eigen)
            g++ -O3 -march=native -std=c++17 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -I"$EIGEN_DIR" \
                -c "$driver/eigen.cpp" -o "$dir/eigen.o"
            link=(--cfg vendor -C "link-arg=$dir/eigen.o" -C link-arg=-lstdc++)
            ;;
        *)
            src=src/lib.rs
            if [[ $i != candidate ]]; then
                rev=5c2705daae59691a59a98c329c975e3dde72b26c
                if [[ $i == interim ]]; then rev=0267ec7253af29c5de9ad895e48594595a38cc8a; fi
                git archive "$rev" src | tar -x -C "$dir"
                src="$dir/src/lib.rs"
            fi
            rustc "${flags[@]}" --crate-name bismuth --crate-type rlib "$src" -o "$dir/libbismuth.rlib"
            link=(--extern "bismuth=$dir/libbismuth.rlib")
            rustc "${flags[@]}" "${link[@]}" "$driver/heap.rs" -o "$dir/bench_openblas"
            for pair in "17 31" "129 385" "2048 1025"; do
                for ty in 64 32; do for ld in 1 6; do
                    printf '%s,' "$i" >> "$out/heap.csv"
                    "$dir/bench_openblas" $pair "$ld" "$ty" >> "$out/heap.csv"
                done; done
            done
            ;;
    esac
    rustc "${flags[@]}" "${link[@]}" "$driver/bench_openblas.rs" -o "$dir/bench_openblas"
    ldd "$dir/bench_openblas" > "$dir/ldd.txt"
done
{
    (cd "$out"; sha256sum */bench_openblas */libbismuth.rlib eigen/eigen.o)
    sha256sum "$driver"/{heap,bench_openblas}.rs comparisons/syrk/heap.rs "$driver/eigen.cpp"
    sha256sum "$OPENBLAS" "$OB34" "$BLIS" "$MKL" "$BLASFEO" | sed 's| .*/|  |'
} > "$out/inputs.sha256"
for seed in 87439 92614831; do
    for pass in a b c d; do
        file="$out/$seed-$pass.csv"
        echo "pass,impl,type,index,mode,m,n,k,ta,tb,pad,alpha,beta,error,hash,first_ns,ns1,ns2,ns3,ns4,ns5,ns6,ns7,ns8,ns9" > "$file"
        order=(base candidate interim ob ob34 mkl blis feo eigen)
        if [[ $pass == b || $pass == d ]]; then order=(eigen feo blis mkl ob34 ob interim candidate base); fi
        for i in "${order[@]}"; do
            "$out/$i/bench_openblas" "$seed" | sed "s/^/$pass,$i,/" >> "$file"
        done
    done
done
python3 -I "$driver/report.py" "$out" > "$out/scores.csv"
