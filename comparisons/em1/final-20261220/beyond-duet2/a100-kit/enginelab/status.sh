#!/bin/bash
set -eu
cd "$(dirname "$0")"
test -s submitted || { echo 'Nothing submitted yet'; exit 1; }
job=$(cat submitted)
sacct -X -j "$job" -o JobID,JobName%12,State%18,ExitCode,Elapsed,NodeList || :
squeue --start -j "$job" -o '%.10i %.12j %.20S %R' 2> /dev/null || :
test -f "lab-$job.log" && grep -E '^(CARD|STAGE1|STAGE2|LAB DONE|===)' "lab-$job.log" | tail -60 | cut -c1-220 || :
