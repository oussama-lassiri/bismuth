#!/usr/bin/env bash
# Runs the frozen gate and then, side by side, what it leaves out: the C interface, core, campaign, pli, the build without
# Cargo, the build for other systems and, where nvcc is installed, the CUDA sources (compiled, not run). Arguments go to gate.sh.
# Needs BISMUTH_LAPACK_LIB as check_abi.sh does, and numpy, h5py and hdf5plugin for Python.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
scripts/gate.sh "$@" || exit 1

mkdir -p target/gate
logs=$(mktemp -d "$PWD/target/gate/all-XXXXXX") || exit 1 # one for each run, so that none reads the results of another
unset PYTHONOPTIMIZE BISMUTH_LIB                           # they would switch the assertions off, or test another library
cargo=(nice -n 10 cargo)
flags=(--release --locked --offline)
names=()
check() { # check NAME COMMAND...: runs it in the background with its own log and exit status
    names+=("$1")
    ( "${@:2}" >"$logs/$1.log" 2>&1; echo $? >"$logs/$1.status" ) &
}
checked() { # aborts on arrays read at an address that their type does not allow
    RUSTFLAGS="-C debug-assertions" "${cargo[@]}" build "${flags[@]}" --manifest-path core/Cargo.toml --features capi --target-dir target/checked &&
        for test in unaligned dirac; do python3 -B "tests/abi_$test.py" target/checked/release/libbismuth.so || return; done &&
        cc -std=c11 -D_GNU_SOURCE -Iinclude tests/abi_sparse.c -Ltarget/checked/release -lbismuth -Wl,-rpath,"$PWD/target/checked/release" -lm -o target/checked/sparse &&
        target/checked/sparse
}
pli() {
    local to=(--manifest-path pli/Cargo.toml --target-dir target/plain)
    python3 -c 'import h5py, hdf5plugin' && "${cargo[@]}" test "${flags[@]}" "${to[@]}" && "${cargo[@]}" build "${flags[@]}" "${to[@]}" &&
        BISMUTH_LIB="$PWD/target/plain/release/libbismuth_pli.so" python3 -B pli/tests/python.py &&
        BISMUTH_LIB="$PWD/target/plain/release/libbismuth_pli.so" python3 -B pli/tests/wave2_python.py
}
elsewhere() { # compiles for other processors and systems, as far as their standard library is installed
    local target; for target in aarch64-unknown-linux-gnu x86_64-apple-darwin x86_64-pc-windows-gnu; do
        if [[ ! -d "$(rustc --print sysroot)/lib/rustlib/$target" ]]; then echo "NOT CHECKED: $target"; continue; fi
        "${cargo[@]}" check "${flags[@]}" --manifest-path core/Cargo.toml --features capi --lib --target "$target" --target-dir target/elsewhere || return
    done
}
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
# The gate above has run the Rust tests with every processor. Here each check would start as many threads again, which mostly
# wait for each other: eight still take the parallel paths, need a quarter of the processor time, and finish earlier.
export BISMUTH_NUM_THREADS="${BISMUTH_NUM_THREADS:-8}"
check abi scripts/check_abi.sh
check checked checked
check core "${cargo[@]}" test "${flags[@]}" --manifest-path core/Cargo.toml --features capi,supervisor --target-dir target/core
check campaign "${cargo[@]}" test "${flags[@]}" --manifest-path campaign/Cargo.toml --target-dir target/plain # with pli, which needs the same library
check pli pli
check rustc scripts/check_rust_core.sh
check elsewhere elsewhere
if command -v "${NVCC:-nvcc}" >/dev/null; then check gpu env OUT=target/gpu scripts/build_gpu.sh; else echo "   NOT CHECKED: the CUDA sources, without nvcc"; fi
wait

bad=0
for name in "${names[@]}"; do
    if [[ "$(<"$logs/$name.status")" == 0 ]]; then echo "   $name: ok"; grep -h "^NOT CHECKED" "$logs/$name.log"; else bad=1; echo "   $name: FAILED"; tail -n 15 "$logs/$name.log"; fi
done
(( bad == 0 )) || { echo "GATE ALL FAIL (logs in $logs)" >&2; exit 1; }
echo "GATE ALL PASS (logs in $logs)"
