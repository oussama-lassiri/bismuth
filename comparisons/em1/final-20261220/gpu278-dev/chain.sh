#!/bin/bash
# After heldout.sh h1n1 em1-t48: second field, final package, then the package's own full-size input step (CPUs 24-31 only).
set -euo pipefail
cd "$(dirname "$0")"
./heldout.sh h1n2 em1-t58
until grep -qsFx PASS logs/check-em1-t48.log; do sleep 20; done
grep -Fxq PASS logs/check-em1-t30.log
./final.sh
mkdir rehearse24
tar xzf release/pleiades-gpu278.tar.gz -C rehearse24
tar xf release/gpu278-fields.tar -C rehearse24/gpu278
cd rehearse24/gpu278
sha256sum --quiet -c SHA256SUMS
python3 -B tests.py
mkdir bin
cp ../../work/full/gpu278/bin/{basis,laph,check_laph} bin/
rustc -O --edition 2021 --extern bismuth=../../work/full/gpu278/bin/libbismuth.rlib base/fields.rs -o bin/fields
LAPH_THREADS=8 nice -n 5 taskset -c 24-31 bash inputs.sh cluster
cat inputs.sha256
python3 -B - <<'P'
from pathlib import Path
from roster import CASES, basis
from trials import sha
h = {n: x for x, n in (l.split() for l in Path("inputs.sha256").read_text().splitlines())}
for case, c in CASES.items():
    for f in c.fields[24]:
        for p in (f, basis(case, f, 24)):
            assert Path(p).stat().st_size in (382205976, 6370099200) and p in h, p
print("INPUTS USABLE FOR ALL CASES")
P
echo "CHAIN DONE $(date)"
