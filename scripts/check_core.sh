#!/usr/bin/env bash
# A separate consumer verifies the dependency path without root Cargo settings.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OPENBLAS_LIB_DIR="$tmp/no-blas" BISMUTH_LAPACK_LIB="$tmp/no-lapack"
cd "$root"
cargo test --release --locked --offline --manifest-path core/Cargo.toml
python3 -B scripts/test_targets.py
cd "$tmp"
mkdir src
cat > Cargo.toml <<'EOF'
[package]
name = "independent-consumer"
version = "0.0.0"
edition = "2021"
publish = false
EOF
python3 - "$root/core" >> Cargo.toml <<'PY'
import json
import sys
print('[dependencies.bismuth]\npackage = "bismuth-core"\npath =', json.dumps(sys.argv[1]))
PY
cat > src/main.rs <<'EOF'
use bismuth::{solve_f64_ir_report, with_max_threads};

fn main() {
    let (x, report) = with_max_threads(1, || {
        solve_f64_ir_report(1, 2, &[1.], &[1., 1e-50]).unwrap()
    });
    assert_eq!(x, vec![1., 1e-50]);
    assert_eq!(report.worst_column_residual, 0.);
    println!("{report:?}");
}
EOF
cargo run --release --offline
if command -v ldd >/dev/null && ldd target/release/independent-consumer | grep -Ei 'openblas|libblas|lapack'; then
    echo "Unexpected vendor linkage" >&2
    exit 1
fi
