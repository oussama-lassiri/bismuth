#!/bin/bash
# Recompute every number and decision from the logs. Each case stands alone; an unfinished one does not hide the others.
set -euo pipefail
cd "$(dirname "$0")"
done=0
for case in em1 light charm; do
    if test -s "$case-0.sha256"; then
        sha256sum --quiet -c "$case-0.sha256"
        for i in 1 2; do if test -s "$case-$i.sha256"; then sha256sum --quiet -c "$case-$i.sha256"; fi; done
        if python3 -B experiment.py replay "$case" report; then done=$((done + 1)); else echo "PARTIAL $case: no verdict"; fi
    else
        echo "NOT FINISHED $case"
    fi
done
grep -hE '^(BREAKDOWN|HOP) ' breakdown-*.log 2> /dev/null || :
echo "CASES WITH A VERDICT: $done of 3"
