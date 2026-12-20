#!/bin/bash
# Prints the result lines and packs the logs. A job that ended early is collected as far as it got.
set -eu
cd "$(dirname "$0")"
test -s submitted || { echo 'Nothing submitted yet'; exit 1; }
job=$(cat submitted)
log=lab-$job.log
if ! grep -q '^LAB DONE' "$log" 2> /dev/null; then
    if squeue -h -j "$job" 2> /dev/null | grep -q .; then echo "NOT FINISHED: job $job is still queued or running"; exit 1; fi
    test -f "$log" || { echo "NOT FINISHED: job $job left no log"; sacct -X -j "$job" -o JobID,State%18,Elapsed || :; exit 1; }
    echo "INCOMPLETE: job $job ended early, state $(sacct -X -n -j "$job" -o State 2> /dev/null | head -1 | tr -d ' '); collecting what exists"
    tail -3 "$log" | cut -c1-220 | sed 's/^/INCOMPLETE last lines: /'
fi
grep -E '^(CARD|STAGE1|STAGE2|LAB DONE)' "$log" | cut -c1-220 || :
parts=("$log")
test -d "out-$job" && parts+=("out-$job")
tar --exclude=cache --exclude=none -czf evidence.tar.gz "${parts[@]}"
sha256sum evidence.tar.gz
