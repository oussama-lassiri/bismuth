#!/usr/bin/env bash
# Smoke-test the vendor-free Cargo build and both direct rustc entry points.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

cargo build --release --locked --offline --manifest-path core/Cargo.toml --target-dir "$scratch/target"
rustc -D warnings --crate-type rlib src/lib.rs --out-dir "$scratch"
rustc -D warnings --edition 2021 --crate-name bismuth --crate-type rlib \
    -C opt-level=3 src/lib.rs --out-dir "$scratch"

rustc --edition 2021 --test -O tests/solver_correctness.rs \
    --extern "bismuth=$scratch/libbismuth.rlib" -o "$scratch/solver_correctness"
BISMUTH_NUM_THREADS=${BISMUTH_NUM_THREADS:-2} "$scratch/solver_correctness" --test-threads=1
