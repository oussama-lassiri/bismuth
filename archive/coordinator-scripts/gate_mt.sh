#!/usr/bin/env bash
# gate_mt.sh <tag>: gate with cap = accepted lines vs main + 120, then 2 extra full bench runs; prints medians of 3 for every row.
set -uo pipefail
R=/home/oussama/.t3/scratch/2026-12-11-paste-this-into-astra-inside-fa2e4ae1; D=/home/oussama/.t3/scratch/bismuth-coordinator/iter
tag=$1; cd "$R"; . ~/.cargo/env
A=$(git diff --numstat main HEAD | grep -v '\.md$' | awk '{s+=$1+$2} END {print s+0}')
T=$( { git diff --numstat HEAD; git ls-files --others --exclude-standard | xargs -r wc -l | grep -v total | awk '{print $1"\t0\t"$2}'; } | grep -v '\.md$' | awk '{s+=$1+$2} END {print s+0}')
echo "accepted=$A this=$T cap=$((A+120))"
scripts/gate.sh $((A+120)) > $D/$tag-gate.log 2>&1; rc=$?; echo "gate exit=$rc" >> $D/$tag-gate.log
grep -E "^   [0-9b]|GATE" $D/$tag-gate.log
[[ $rc == 0 ]] || exit $rc
cp target/gate/bench.log $D/$tag-bench1.log
for r in 2 3; do OPENBLAS_NUM_THREADS=1 target/release/bench_openblas > $D/$tag-mt$r.log 2>&1; done
python3 -I - "$D/$tag" <<'PY'
import sys, re, statistics as st
base=sys.argv[1]; rows={}
for f in [base+"-bench1.log", base+"-mt2.log", base+"-mt3.log"]:
    for line in open(f):
        c=[x.strip() for x in line.strip().strip("|").split("|")]
        if len(c)>=6 and re.fullmatch(r"\d+x\d+x\d+", c[1] or ""):
            rows.setdefault((c[0],c[1],c[2]),[]).append((float(c[4]),float(c[5])))
for (s,sh,t),v in rows.items():
    ob=st.median([x[0] for x in v]); bi=st.median([x[1] for x in v]); n=len(v)
    flag="" if bi>=ob else "  <-- behind"
    print(f"{s[:24]:24} {sh:15} {t} n={n} OB {ob:8.2f} BI {bi:8.2f} {100*bi/ob:6.1f}%{flag}")
PY
