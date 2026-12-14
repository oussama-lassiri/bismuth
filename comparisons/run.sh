#!/usr/bin/env bash
# One vendor per process. Pin this script externally, e.g. taskset -c 0-3.
set -euo pipefail
out=${1:?pass a new output directory}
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
