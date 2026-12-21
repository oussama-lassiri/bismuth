#!/bin/bash
set -eu
cd "$(dirname "$0")"
for phase in prep diagnostic rank; do
    test -s "submitted/$phase" || continue
    job=$(cat "submitted/$phase")
    sacct -X -j "$job" -o JobID,JobName%20,State,ExitCode,Elapsed,NodeList
    file="$phase-$job.log"
    if test -f "$file"; then
        grep -E '^(PREP PASS|SMOKE PASS|START |CHECKED |BUDGET |DECISION |TEST_GPU_TRANSPOSE |COMPLETE |INCOMPLETE )' "$file" | tail -8
        if ! grep -Eq '^(COMPLETE |PREP PASS)' "$file"; then tail -4 "$file" | cut -c1-220; fi
    fi
done
