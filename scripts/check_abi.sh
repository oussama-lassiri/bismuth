#!/usr/bin/env bash
# Independent vendor differential tests and native LP64/ILP64 C callers.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
if [[ -z "${BISMUTH_LAPACK_LIB:-}" || ! -f "$BISMUTH_LAPACK_LIB" ]]; then
    echo 'Set BISMUTH_LAPACK_LIB to an independent LP64 OpenBLAS shared library with LAPACK and LAPACKE.' >&2
    exit 2
fi
reference=$(realpath -- "$BISMUTH_LAPACK_LIB")
output="$repo/target/abi"
lp64_dir="$output/lp64"
ilp64_dir="$output/ilp64"
lp64_lib="$lp64_dir/release/libbismuth.so"
ilp64_lib="$ilp64_dir/release/libbismuth.so"
if [[ "$reference" -ef "$lp64_lib" || "$reference" -ef "$ilp64_lib" ]]; then
    echo 'The reference and Bismuth must be different libraries.' >&2
    exit 2
fi

unset PYTHONOPTIMIZE # it would switch the assertions off
export OPENBLAS_NUM_THREADS=1
python3 -B - "$reference" <<'PY'
import ctypes
import os
import sys

library = ctypes.CDLL(sys.argv[1], mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
config = library.openblas_get_config
config.restype = ctypes.c_char_p
name = config().decode()
if "OpenBLAS" not in name or "USE64BITINT" in name:
    sys.exit(f"Expected independent LP64 OpenBLAS, got {name!r}")
getattr(library, "LAPACKE_dgetrf")
import numpy  # Required by the differential suites.
print("Reference:", name.strip(), flush=True)
PY

build=(cargo build --release --locked --offline --manifest-path core/Cargo.toml)
"${build[@]}" --features capi --target-dir "$lp64_dir" &
"${build[@]}" --features ilp64 --target-dir "$ilp64_dir"
wait $!

logs=$(mktemp -d "$output/logs-XXXXXX")
trap 'rm -rf -- "$logs"' EXIT
touch "$logs/.passed" # a line for each test that passed: not every bash keeps the exit status of a job that ended early
started=0
running=0
start() { # start NAME COMMAND...: runs a test next to the others, at most ABI_JOBS (4) at a time
    if ((running >= ${ABI_JOBS:-4})); then wait -n || :; running=$((running - 1)); fi
    (
        code=0
        "${@:2}" >"$logs/$1" 2>&1 || code=$?
        flock 9 # one report at a time
        if ((code == 0)); then cat "$logs/$1"; echo "$1" >>"$logs/.passed"; else echo "FAILED: $1"; tail -n 40 "$logs/$1"; fi
    ) 9>"$logs/.lock" &
    started=$((started + 1)) running=$((running + 1))
}
finish_all() { wait; running=0; }

compiler=("${CC:-cc}" -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -Iinclude)
linked() { # linked BINARY DIRECTORY SOURCE FLAG...: builds a C caller of the library and runs it
    "${compiler[@]}" "${@:4}" "$3" -L"$2/release" -lbismuth -Wl,-rpath,"$2/release" -lm -pthread -o "$1" && "$1"
}
compared() { # compared BINARY SOURCE: builds a C program that loads both libraries and runs it
    "${compiler[@]}" "$2" -ldl -lm -o "$1" && "$1" "$lp64_lib" "$reference"
}
for test in tests/capi_test.c tests/abi_errors.c tests/abi_sparse.c; do
    name=$(basename -- "$test" .c)
    start "$name" linked "$output/$name" "$lp64_dir" "$test"
done
for test in tests/capi_vectors.c tests/capi_banded.c; do
    name=$(basename -- "$test" .c)
    start "$name" compared "$output/$name" "$test"
done
for test in tests/*_ilp64.c tests/abi_errors.c tests/abi_sparse.c; do
    name="$(basename -- "$test" .c)"
    [[ "$name" == *_ilp64 ]] || name="${name}_ilp64"
    start "$name" linked "$output/$name" "$ilp64_dir" "$test" -DBISMUTH_ILP64
done
for test in tests/abi_*.py; do
    [[ "$test" == tests/abi_threads.py ]] || start "$(basename -- "$test")" python3 -B "$test" "$lp64_lib" "$reference"
done
finish_all

# These count threads, fork or wait for each other, so each has the machine to itself.
ABI_JOBS=1
start abi_process linked "$output/abi_process" "$lp64_dir" tests/abi_process.c
start abi_threads.py python3 -B tests/abi_threads.py "$lp64_lib" "$reference"
start abi_threads_ilp64 python3 -B tests/abi_threads.py "$ilp64_lib" --ilp64
finish_all

(($(wc -l <"$logs/.passed") == started)) || exit 1
echo 'ABI CONFORMANCE PASS'
