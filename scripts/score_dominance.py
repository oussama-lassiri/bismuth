#!/usr/bin/env python3
"""Combine stdout logs from three full bench_dominance runs. Python 3, standard library only."""
import hashlib, math, re, sys
from pathlib import Path
def read(path):
    text = path.read_text(encoding="utf-8")
    rows, flags = {}, {}
    pairs = re.findall(r"^(solve_ir|inverse_ir) (\d+): internal (\S+), fallback (true|false)\n"
                       r"residual \1 \2 (1|24) \((1t|24c)\): OB (\S+) BI (\S+)$", text, re.M)
    assert len(pairs) == len(re.findall(r"^(?:solve|inverse)_ir .*internal ", text, re.M)) == 8, path
    for cat, n, err, flag, w, suite, ob, bi in pairs:
        key = (cat, n, "f64", f"{w} ({suite})")
        assert key not in flags and (w, suite) in [("1","1t"), ("24","24c")], key
        assert 0 <= float(err) <= 1e-13 * math.sqrt(int(n)) and 0 <= float(ob) < math.inf, key
        assert 0 <= float(bi) < 1e-13 * math.sqrt(int(n)), key
        flags[key] = (flag == "true", float(bi))
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith("| Category "):
            continue
        *labels, ot, bt, ratio, err, oc, bc = map(str.strip, line.strip("|").split("|"))
        key = tuple(labels)
        cpu, _, mark = bc.partition(" ")
        assert len(key) == 4 and key not in rows and mark in ("", "⚠ low utilization"), line
        assert all(0 <= float(x) < math.inf for x in (ot, bt, ratio, err, oc, cpu)), line
        assert float(ot) > 0 and float(bt) > 0, line
        assert abs(float(ot)/float(bt)-float(ratio)) <= .006+.0006*(1+float(ratio))/float(bt), line
        if key[0].endswith("_ir"):
            assert math.isclose(flags[key][1], float(err), rel_tol=.00056), line
        rows[key] = (ot, bt, err, oc, cpu, bool(mark))
    assert len(rows) == 110 and flags.keys() <= rows.keys(), path
    labels = "\n".join(sorted("|".join(k) for k in rows))  # Frozen list of 110 standard cases
    assert hashlib.sha256(labels.encode()).hexdigest() == "a04bae9b39abb6a3bad477065c44fc2bc982b450a24a076dc9347071423a5897", path
    return rows, flags
if not __debug__ or len(sys.argv) != 4:
    sys.exit("Run python3 scripts/score_dominance.py run1.log run2.log run3.log without -O")
paths = list(map(Path, sys.argv[1:]))
assert len({p.read_bytes() for p in paths}) == 3, "reused log"
runs, flags = zip(*(read(p) for p in paths))
for path in paths:
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
for key in flags[0]:
    print(*key, "fallback on", sum(f[key][0] for f in flags), "of 3 validated outputs")
# A row in which a library left cores idle in any run does not compare like with like, for instance 24 callers of one
# OpenBLAS thread each against one Bismuth pool, or a routine that one side runs on one core. Those rows are listed apart,
# so that no score taken from the first table counts them.
low = {key for key in runs[0] if any(r[key][5] for r in runs)}
def table(title, keys):
    print(f"\n{title}: {len(keys)} rows")
    print("\n| Category | Shape | Type | Threads | OpenBLAS ms | bismuth ms | Speedup x | Max error | OB cpu/wall | BI cpu/wall |")
    print("|---|---|---|---|--:|--:|--:|--:|--:|--:|")
    for key in keys:
        ot, bt, err, oc, bc, hot = zip(*(r[key] for r in runs))
        ob, bi, co, cb = (sorted(x, key=float)[1] for x in (ot, bt, oc, bc))
        suffix = " ⚠ low utilization" if any(hot) else ""
        print("| " + " | ".join((*key, ob, bi, f"{float(ob)/float(bi):.4f}", max(err, key=float), co, cb+suffix)) + " |")
table("Like for like", [key for key in runs[0] if key not in low])
table("Low utilization, not part of any score", [key for key in runs[0] if key in low])
