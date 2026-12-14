#!/usr/bin/env bash
# Run the frozen gate, then repeat its unmodified throughput suite twice.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
trap 'echo "MULTIRUN FAIL" >&2' ERR
(( $# <= 1 ))
command -v cargo >/dev/null || . "$HOME/.cargo/env"
command -v python3 >/dev/null
export OPENBLAS_NUM_THREADS=1
scripts/gate.sh "$@"
logs=$(mktemp -d target/gate/throughput.XXXXXXXX)
echo "Throughput logs in $logs"
cp target/gate/bench.log "$logs/1.log"
for i in 2 3; do
    cargo run --release --bin bench_openblas > "$logs/$i.log"
done
python3 -I scripts/targets.py "$logs"
echo "MULTIRUN PASS (complete measurements, see individual SPEC scores above)"
