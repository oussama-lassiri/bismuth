#!/bin/bash
set -euo pipefail
src=$(dirname "$0")
bash "$src/local_visit.sh" pam-os 8 0x526600 12 P1 7
for k in 0 1 2; do
    bash "$src/local_visit.sh" pam-os 24 0x526601 12 "F$k" "$((7+8*k))"
done
