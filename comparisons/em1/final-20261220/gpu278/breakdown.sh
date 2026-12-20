#!/bin/bash
# breakdown.sh 24|8 : also used by the local rehearsal
set -euo pipefail
n=$1
out=breakdown-$n
mkdir "$out"
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,clocks.max.sm --format=csv > "$out/card.txt"
lists=1,2,3,4,6,8,12
[[ $n == 8 ]] && lists=1,2,4
LD_LIBRARY_PATH=$PWD/bin/duet2:$LD_LIBRARY_PATH timeout 600 bin/bench_openblas_hop $((2 * n)) "$n" 24 "$lists" > "$out/hop.txt"
sed "s/^/HOP /" "$out/hop.txt"
python3 -B - "$n" "$out" <<'PY'
import sys
from pathlib import Path
from roster import CASES, basis, roster
from trials import launch
n, out = int(sys.argv[1]), Path(sys.argv[2])
for case, c in CASES.items():
    field = c.fields[n][0]
    for k in (1, 3):
        arm = f"DUET2-z{k}"
        log = out / f"{case}-z{k}.log"
        args = [field, n, c.mass, c.tag, "tune", out / "none", n, basis(case, field, n)]
        code = launch(log, args, case, arm, roster(case)[arm], n == 8, engine="bin/profile2")
        rows = [l for l in log.read_text(errors="replace").splitlines() if l.startswith("PROFILE2 ")]
        print("BREAKDOWN", case, arm, "exit", code, rows[-1] if rows else "none", flush=True)
PY
