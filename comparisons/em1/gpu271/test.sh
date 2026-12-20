#!/bin/bash
# From an isolated run directory using the binary selection in local_visit.sh.
set -euo pipefail
here=$(dirname "$0")
# Pair12 vs Edge12 (primary) vs Crest12 (aggressive boundary test).
# Same three fresh scored batches per field; reverse positions on second field.
arms=(shift edge crest)
for k in 0 1 2; do
    for f in 0 1; do
        for j in 0 1 2; do
            i=$(((k + (f == 0 ? j : 2-j)) % 3))
            bash "$here/local_visit.sh" "${arms[i]}" 24 "0x52660$((6+f))" 12 "Y${f}l$k" "$((6+8*k))"
        done
    done
done
