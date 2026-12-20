#!/bin/bash
set -eu
cd "$(dirname "$0")"
if ! test -s submitted/prep; then echo 'Nothing submitted yet: run bash submit.sh'; exit 1; fi
ids=$(paste -sd, <(cat submitted/*))
sacct -X -j "$ids" -o JobID,JobName%20,State%18,ExitCode,Elapsed,NodeList || :
squeue --start -j "$ids" -o '%.10i %.18j %.20S %.14Y %R' 2> /dev/null || :
if test -d ../qlaph-cluster/submitted; then
    echo '=== QUDA-LapH (optional) ==='
    sacct -X -j "$(paste -sd, <(cat ../qlaph-cluster/submitted/*))" -o JobID,JobName%20,State%18,ExitCode,Elapsed || :
    grep -hE '^(===|BUILD PASS|RUN DONE|exit )' ../qlaph-cluster/{build,run}-*.log 2> /dev/null | tail -6 || :
fi
for f in submitted/*; do
    name=${f##*/}
    log="$name-$(cat "$f").log"
    test -f "$log" || continue
    echo "=== $name ==="
    grep -E '^(START |FROZEN |LAPH |REJECTED |LOST |PASS |PREP PASS|INCOMPLETE |BREAKDOWN |ValueError:)' "$log" | tail -4 | cut -c1-200 || :
    if ! grep -Eq '^(PASS |PREP PASS)' "$log"; then tail -2 "$log" | cut -c1-200; fi
done
