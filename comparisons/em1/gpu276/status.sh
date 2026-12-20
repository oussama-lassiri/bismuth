#!/bin/bash
set -eu
cd "$(dirname "$0")"
if ! test -s submitted/prep; then echo 'No saved prep ID; inspect squeue before retry.'; exit 1; fi
ids=$(paste -sd, <(cat submitted/*))
sacct -X -j "$ids" -o JobID,JobName%20,State%18,ExitCode,Elapsed,NodeList
squeue --start -j "$ids" -o '%.10i %.18j %.20S %.14Y %R' || :
for f in submitted/*; do
    name=${f##*/}
    log="$name-$(cat "$f").log"
    test -f "$log" || continue
    echo "=== $name ==="
    grep -E '^(START |CHECKED |FROZEN |PASS |PREP PASS|INCOMPLETE |ValueError:)' "$log" | tail -3 | cut -c1-160 || :
    if ! grep -Eq '^(PASS |PREP PASS)' "$log"; then tail -2 "$log" | cut -c1-160; fi
done
