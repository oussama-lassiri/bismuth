#!/usr/bin/env bash
# One vendor per process. Pin this script externally, e.g. taskset -c 0-3.
set -euo pipefail
out=${1:?pass a new output directory}
if [[ $# -gt 2 || ( $# -eq 2 && $2 != --separate ) ]]; then
    echo "usage: $0 OUT [--separate]" >&2
    exit 2
fi
mkdir "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
: "${OB_LIB:?set a trusted LP64 OpenBLAS library path}"
: "${BISMUTH_LAPACK_LIB:?set a trusted LP64 LAPACK-enabled OpenBLAS path}"
: "${MKL_LIB:?set a trusted LP64 oneMKL runtime path}"
: "${BLIS_LIB:?set a trusted LP64 BLIS library path}"
bin=${COMPARISON_BIN:-target/release/bench_openblas}
n=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
{
    rustc -Vv
    uname -sm
    grep -m1 'model name' /proc/cpuinfo || true
    grep Cpus_allowed_list /proc/self/status
    printf 'RUSTFLAGS=%s\n' "${RUSTFLAGS-}"
    sha256sum "$bin" Cargo.lock src/*.rs src/native/*.rs "$OB_LIB" "$BISMUTH_LAPACK_LIB" "$MKL_LIB" "$BLIS_LIB"
} > "$out/inputs.txt"
export MKL_DYNAMIC=FALSE MKL_INTERFACE_LAYER=LP64 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
if [[ ${2-} == --separate ]]; then
    # In each pass run Rust, OpenBLAS, oneMKL and BLIS separately.
    # Reverse the actual process order in pass B. Never mix their pools.
    for family in products outer solves; do
        args=()
        workers=$n
        if [[ $family == outer ]]; then args=(--outer); workers=1; fi
        if [[ $family == solves ]]; then args=(--solves); fi
        programs=(rust OB_LIB MKL_LIB BLIS_LIB)
        if [[ $family == solves ]]; then programs=(rust OB_LIB MKL_LIB); fi
        for pass in a b; do
            file="$out/$family-$pass"
            for ((i=0; i<${#programs[@]}; i++)); do
                key=${programs[i]}
                if [[ $pass == b ]]; then key=${programs[${#programs[@]}-1-i]}; fi
                lib=${!key-}
                if [[ $family == solves && $key == OB_LIB ]]; then lib=$BISMUTH_LAPACK_LIB; fi
                (
                    unset OB_LIB MKL_LIB BLIS_LIB
                    if [[ $key != rust ]]; then export "$key=$lib"; fi
                    export OPENBLAS_NUM_THREADS=$workers MKL_NUM_THREADS=$workers BLIS_NUM_THREADS=$workers OMP_NUM_THREADS=$workers
                    "$bin" --separate "${args[@]}" > "$file-$key.raw" 2> "$file-$key.log"
                )
                if ((i == 0)); then head -n 1 "$file-$key.raw" > "$file.csv"; fi
                tail -n +2 "$file-$key.raw" >> "$file.csv"
            done
            python3 -I summarize.py "$file.csv" > "$file-summary.csv"
        done
    done
    exit 0
fi
run() {
    local id=$1 key=$2 library=$3 workers=$4
    shift 4
    (
        unset OB_LIB MKL_LIB BLIS_LIB
        export "$key=$library"
        export OPENBLAS_NUM_THREADS="$workers" MKL_NUM_THREADS="$workers" BLIS_NUM_THREADS="$workers" OMP_NUM_THREADS="$workers"
        "$bin" "$@" > "$out/$id.csv" 2> "$out/$id.log"
        python3 -I summarize.py "$out/$id.csv" > "$out/$id-summary.csv"
    )
}
for key in OB_LIB MKL_LIB BLIS_LIB; do
    run "products-$key" "$key" "${!key}" "$n"
    run "outer-$key" "$key" "${!key}" 1 --outer
done
run solve-ob OB_LIB "$BISMUTH_LAPACK_LIB" "$n" --solves
run solve-mkl MKL_LIB "$MKL_LIB" "$n" --solves
