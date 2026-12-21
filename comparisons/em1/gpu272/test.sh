#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
for v in leja three; do bash "$src/local_visit.sh" "$v" 8 0x526600 12 S 7; done
arms=(shift leja three crest)
for j in 0 1 2;do
  for i in 0 1 2 3;do
    bash "$src/local_visit.sh" "${arms[(i+j)%4]}" 24 0x526601 12 "F$j" "$((7+8*j))"
  done
done
