#!/usr/bin/env bash
# Run inside an allocated GPU environment. CPU affinity is inherited.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="$PWD/target/rsi/supervisor"
mkdir -p "$out"
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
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
lib="${CARGO_TARGET_DIR:-campaign/target}/release"
cargo rustc --manifest-path campaign/Cargo.toml --release --offline --locked --features cuda \
    --bin bench_openblas -- -L native="$out" -l dylib=dirac_gpu
cp "$lib/bench_openblas" "$out/bench_openblas"
export LD_LIBRARY_PATH="$out:${LD_LIBRARY_PATH:-}"
if [[ ${1:-} == --build-only ]]; then exit 0; fi
"$out/bench_openblas" | tee "$out/small.log"
"$out/bench_openblas" --medium | tee "$out/medium.log"
"$out/bench_openblas" --manager | tee "$out/manager-small.log"
"$out/bench_openblas" --manager --medium | tee "$out/manager-medium.log"
"$out/bench_openblas" --campaign --medium --compare | tee "$out/campaign.log"
"$out/bench_openblas" --campaign-wide --compare | tee "$out/campaign-wide.log"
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
