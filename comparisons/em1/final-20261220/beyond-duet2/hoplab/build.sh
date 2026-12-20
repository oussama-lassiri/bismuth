#!/bin/bash
# Build the hop lab against the read-only race kit tree. Output: ../bin/hoplab and ../bin/cometlab
set -euo pipefail
cd "$(dirname "$0")"
G=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277
W=$G/race/work/r8/gpu278
C=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/duet-frontier/Comet/comet
( cd "$G" && source dev/env.sh && cd - >/dev/null
  nv=(nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -I"$W/bismuth/gpu" -I"$W" -Xcompiler -fopenmp -I"$W/bin/duet" -I"$W/duet-src")
  "${nv[@]}" -I"$W/engine" -I. -I../duet3 hoplab.cu -lcublas -lgomp -o ../bin/hoplab
  "${nv[@]}" -DCOMET -I"$C" hoplab.cu -lcublas -lgomp -o ../bin/cometlab )
