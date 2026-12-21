#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for job in em1like light em1 charm; do
    if ! test -s "submitted/$job"; then echo "$job not submitted"; continue; fi
    id=$(cat "submitted/$job")
    sacct -X -n -j "$id" -o JobID,State,ExitCode,Elapsed,NodeList
    file=$job-$id.log
    if ! test -f "$file"; then echo "$job has not started"; continue; fi
    if grep -q '^CPU278 COMPLETE' "$file"; then python3 -B report.py "$file"; else tail -4 "$file" | cut -c1-200; fi
done
