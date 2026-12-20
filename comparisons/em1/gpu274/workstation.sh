#!/bin/bash
# New extraction, native CUDA+MPICH environment as in rehearse.sh.
# Uses only the pinned GPU274 code and local fixture generators.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
export PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
test ! -e bin
mkdir bin
# Allow N=16 only in this private workstation build, never in the A100 package.
sed -i 's/smoke || n == 24/smoke || n == 16 || n == 24/' bench_openblas.cpp
sed -i 's/n == 8 || n == 24/n == 8 || n == 16 || n == 24/' slice.cpp
sed -i 's/times != 16 \&\& times != 48/times != 16 \&\& times != 32 \&\& times != 48/' compare.cpp
sed -i 's/8 | 24/8 | 16 | 24/' basis.rs
sed -i '/for (n, seed) in/c\    for (n, seed) in [(16,0x526622),(24,0x526624),(24,0x526625)] {' base/fields.rs
sed -e '/^mkdir bin$/d' -e '/^bin\/basis 8/,$d' build.sh | taskset -c 16-23 bash
taskset -c 16-23 bin/basis 16
cp "$src"/{audit.py,resident.py} .
bash "$src/local.sh"
python3 -B audit.py
for mass in charm light; do
    taskset -c 0-15 python3 -B resident.py "$mass"
    python3 -B resident.py "$mass" replay
done
