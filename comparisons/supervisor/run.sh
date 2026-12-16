#!/usr/bin/env bash
# Run inside an allocated GPU environment. CPU affinity is inherited.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="$PWD/target/rsi/supervisor"
mkdir -p "$out"
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
cargo build --manifest-path core/Cargo.toml --release --offline
nvcc -O3 -std=c++17 -arch="${ARCH:-sm_80}" --shared -Xcompiler -fPIC -Xptxas=-v \
    gpu/dirac_gpu.cu -lcublas -o "$out/libdirac_gpu.so" 2>"$out/ptxas.log" || {
    tail -30 "$out/ptxas.log"
    exit 1
}
grep -c 'bytes spill' "$out/ptxas.log"
if grep -E '[1-9][0-9]* bytes spill (stores|loads)' "$out/ptxas.log"; then
    exit 1
fi
if [[ -n "${EBROOTCUDA:-}" ]]; then export LIBRARY_PATH="$EBROOTCUDA/lib64:${LIBRARY_PATH:-}"; fi
rustc --edition 2021 -O --extern bismuth="${CARGO_TARGET_DIR:-core/target}/release/libbismuth.rlib" \
    -L native="$out" -l dylib=dirac_gpu comparisons/supervisor/bench_openblas.rs -o "$out/bench_openblas"
export LD_LIBRARY_PATH="$out:${LD_LIBRARY_PATH:-}"
"$out/bench_openblas" | tee "$out/small.log"
"$out/bench_openblas" --medium | tee "$out/medium.log"
"$out/bench_openblas" --manager | tee "$out/manager-small.log"
"$out/bench_openblas" --manager --medium | tee "$out/manager-medium.log"
shared=$(mktemp -d "$out/peers.XXXXXXXX")
"$out/bench_openblas" --peer "$shared" 0 > "$shared/a.log" &
first=$!
"$out/bench_openblas" --peer "$shared" 1 > "$shared/b.log" &
second=$!
wait "$first"
wait "$second"
awk '/^PEER / {print; n++; work+=$3; hits+=$4} END {exit !(n==2 && work==20 && hits==20)}' "$shared/"*.log
echo 'PEER PASS'
"$out/bench_openblas" --staff | tee "$out/staff.log"
