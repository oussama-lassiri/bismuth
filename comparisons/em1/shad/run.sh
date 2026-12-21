#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
export EXPECT_ENGINE="$PWD/bin/shad/libshad.so" LD_LIBRARY_PATH="$PWD/bin/shad:${LD_LIBRARY_PATH:-/usr/lib}"
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=16
field=0x526600
if [ "$1" = 24 ]; then field=0x526601; fi
for rank in 32 64; do
    dir=$(mktemp -d "$PWD/trial-$1-$rank.XXXXXXXX")
    echo "$dir"
    cp "$src/ritz.py" "$dir/"
    (cd "$dir"; taskset -c 0-15 ../bin/bench_openblas_shad "../$field" "$1" "$rank" >raw.log 2>&1 || { tail -14 raw.log; exit 1; }
    grep -E '^(RITZ|TRAIN|TEST|RUN|SETUP|DECISION)' raw.log)
done
