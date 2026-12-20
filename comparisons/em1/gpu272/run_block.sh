#!/bin/bash
set -euo pipefail
export EXPECT_ENGINE="$PWD/bin/gcro/lib269_clean.so" LD_LIBRARY_PATH="$PWD/bin/gcro:${LD_LIBRARY_PATH:-/usr/lib}"
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=16
case "$1" in
  8) field=0x526600;;
  24) field=0x526601;;
  *) exit 2;;
esac
test ! -e "block-$1.log"
taskset -c 0-15 bin/bench_openblas_block "$field" "$1" >"block-$1.log" 2>&1 || { tail -10 "block-$1.log";exit 1; }
grep -E '^(TEST|HARMONIC|RUN|GCRO|REFRESH|DECISION|REJECT )' "block-$1.log"
