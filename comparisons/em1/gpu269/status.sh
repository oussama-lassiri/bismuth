#!/bin/bash
set -eu
cd "$(dirname "$0")"
ids=$(paste -sd, <(cat submitted/*))
sacct -X -j "$ids" -o JobID,JobName%24,State,ExitCode,Elapsed,NodeList
squeue --start -u "$USER"
for phase in prep profile rank slice-charm slice-light; do
    test -s "submitted/$phase" || continue
    file="$phase-$(cat "submitted/$phase").log"
    if test -f "$file"; then
        echo "=== $file ==="
        grep -E '^(PREP PASS|PASS |START |CHECKED |PROFILE |SLICE_SECONDS |DECISION |COMPLETE |INCOMPLETE )' "$file" | tail -14
        if ! grep -Eq '^(PASS |PREP PASS)' "$file"; then tail -4 "$file" | cut -c1-220; fi
    fi
done
