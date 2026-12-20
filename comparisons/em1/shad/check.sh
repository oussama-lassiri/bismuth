#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/check"; rmdir "$tmp"' EXIT
rustc --edition 2021 --test policy.rs -o "$tmp/check"
"$tmp/check"
OPENBLAS_NUM_THREADS=1 python3 -B test_ritz.py
