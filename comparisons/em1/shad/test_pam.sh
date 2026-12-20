#!/bin/bash
set -euo pipefail
src=$(dirname "$0")
for k in 0 1 2; do
    methods=(shift pam crest)
    for i in 0 1 2; do
        variant=${methods[(i+k)%3]}
        bash "$src/local_visit.sh" "$variant" 24 0x526601 12 "F$k" "$((7+8*k))"
    done
done
