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
"${build[@]}" --features capi --target-dir "$lp64_dir"
"${build[@]}" --features ilp64 --target-dir "$ilp64_dir"

compiler=("${CC:-cc}" -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -Iinclude)
for test in tests/capi_test.c tests/abi_errors.c tests/abi_process.c tests/abi_sparse.c; do
    binary="$output/$(basename -- "$test" .c)"
    "${compiler[@]}" "$test" -L"$lp64_dir/release" -lbismuth \
        -Wl,-rpath,"$lp64_dir/release" -lm -pthread -o "$binary"
    "$binary"
done

for test in tests/capi_vectors.c tests/capi_banded.c; do
    binary="$output/$(basename -- "$test" .c)"
    "${compiler[@]}" "$test" -ldl -lm -o "$binary"
    "$binary" "$lp64_lib" "$reference"
done
for test in tests/*_ilp64.c tests/abi_errors.c tests/abi_sparse.c; do
    binary="$output/$(basename -- "$test" .c)"
    if [[ "$test" == tests/abi_errors.c || "$test" == tests/abi_sparse.c ]]; then
        binary="${binary}_ilp64"
    fi
    "${compiler[@]}" -DBISMUTH_ILP64 "$test" -L"$ilp64_dir/release" -lbismuth \
        -Wl,-rpath,"$ilp64_dir/release" -lm -pthread -o "$binary"
    "$binary"
done
for test in tests/abi_*.py; do
    python3 -B "$test" "$lp64_lib" "$reference"
done
python3 -B tests/abi_threads.py "$ilp64_lib" --ilp64

echo 'ABI CONFORMANCE PASS'
