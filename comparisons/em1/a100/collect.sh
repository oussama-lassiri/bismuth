#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ ${1:-} != --partial ]]; then
    for phase in prep diagnostic rank; do
        job=$(cat "submitted/$phase")
        state=$(sacct -n -X -P -j "$job" -o State%32)
        case "$state" in
            COMPLETED) ;;
            FAILED|TIMEOUT|CANCELLED*|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)
                echo "$phase: $state; collecting failure logs, not a successful result." >&2 ;;
            *)
                echo "Not collecting yet: $phase ($job) is ${state:-unknown}." >&2
                exit 1 ;;
        esac
    done
fi
shopt -s nullglob
files=(REVISION A100-schedule.csv SHA256SUMS submitted *.log *.txt *.ldd *.sha256)
for phase in smoke diagnostic rank; do
    if test -d "$phase"; then
        files+=("$phase"/*.log "$phase"/*.csv "$phase"/*.jsonl)
    fi
done
tar -czf evidence.tar.gz "${files[@]}"
sha256sum evidence.tar.gz
