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
python3 -I - "$logs" <<'PY'
from math import isfinite
from pathlib import Path
from statistics import median
import sys

groups = {
    ("Small (1T)", 1): ["16x16x16", "32x32x32", "64x64x64"],
    ("Skinny (1T)", 1): ["4096x16x64", "16x4096x64", "1024x32x1024"],
    ("Large (1T)", 1): ["512x512x512", "1024x1024x1024", "2048x2048x2048"],
    ("Large (24 cores, 8P+16E)", 24): ["1024x1024x1024", "2048x2048x2048"],
    ("Large (8 P-cores)", 8): ["1024x1024x1024", "2048x2048x2048"],
}
rows = {(g, s, t, n): [] for (g, n), sizes in groups.items() for s in sizes for t in ("f64", "f32")}
for run in (1, 2, 3):
    for line in (Path(sys.argv[1]) / f"{run}.log").read_text().splitlines():
        if not line.startswith(("| Small ", "| Skinny ", "| Large ")):
            continue
        group, shape, ty, count, ob, bi, *_ = map(str.strip, line.strip("|").split("|"))
        samples = rows[group, shape, ty, int(count)]
        pair = float(ob), float(bi)
        if len(samples) != run - 1 or not all(isfinite(x) and x > 0 for x in pair):
            sys.exit(f"Invalid or duplicate sample in run {run}: {line}")
        samples.append(pair)
    if any(len(v) != run for v in rows.values()):
        sys.exit(f"Missing throughput data in run {run}")

print("Medians in GFLOP/s, per library over three complete runs")
for (group, shape, ty, _), samples in rows.items():
    ob, bi = map(median, zip(*samples))
    print(f"{group:24} {shape:15} {ty} n=3 OB {ob:8.2f} BI {bi:8.2f} {100*bi/ob:6.1f}%")
PY
echo "MULTIRUN PASS"
