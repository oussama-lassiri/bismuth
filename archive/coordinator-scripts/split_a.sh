#!/usr/bin/env bash
# split_a.sh: put "commit A" (audited F3 snapshot + F4's capped admission + F4's tests) into the working tree,
# after saving the full working tree as a snapshot commit object (printed, also saved to iter/ALL.ref).
set -euo pipefail
R=/home/oussama/.t3/scratch/2026-12-11-paste-this-into-astra-inside-fa2e4ae1; D=/home/oussama/.t3/scratch/bismuth-coordinator/iter
cd "$R"
git add -A; ALL=$(git commit-tree "$(git write-tree)" -p HEAD -m "snapshot all (F3+P2B+F4)"); git reset -q; echo "$ALL" > $D/ALL.ref
F3=$(cat $D/F3.ref)
cap=$(grep -o "(k <= 128 || (n <= 32 && k <= 1024 && " src/blis.rs | head -1)
[[ -n "$cap" ]] || { echo "capped admission not found in working tree"; exit 1; }
git show $F3:src/blis.rs > src/blis.rs
git show $F3:src/ukr.rs > src/ukr.rs
python3 -I - src/blis.rs <<'PY'
import sys
p=sys.argv[1]; t=open(p).read()
o="(k <= 128 || (n <= 32 && (m.saturating_mul"
assert t.count(o)==1, "F3 admission"
t=t.replace(o, "(k <= 128 || (n <= 32 && k <= 1024 && (m.saturating_mul",1); open(p,"w").write(t)
PY
git show $ALL:tests/direct.rs > tests/direct.rs   # F4's tests (P2B never touched this file)
echo "commit A content in working tree; full tree saved as $ALL"; git diff --numstat HEAD
