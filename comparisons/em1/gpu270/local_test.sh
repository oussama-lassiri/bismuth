#!/bin/bash
set -euo pipefail
for v in stream both; do bash local_visit.sh "$v" 8 0x526600 12 T0 4; done
# Balanced ABC / CBA / BCA / ACB / CAB / BAC, new inputs not used for fitting.
for k in 0 1 2; do
    for f in 0 1; do
        methods=(base:8 base:12 shift:12)
        for i in 0 1 2; do
            j=$(((k+(f?2-i:i))%3))
            method=${methods[j]}
            bash local_visit.sh "${method%:*}" 24 "0x52660$((1+f))" "${method#*:}" "H${f}l$k" "$((7+8*k))"
        done
    done
done
# Separate engineering check; not a fourth arm for the primary endpoint.
for v in stream both; do bash local_visit.sh "$v" 24 0x526601 12 R0l0 8; done
