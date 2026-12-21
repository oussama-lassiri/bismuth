#!/bin/bash
# Optional storage control, not a scored arm. The full volume needs more than 16 GiB.
set -euo pipefail
export EXPECT_ENGINE="$PWD/bin/gcro32/lib269_clean.so" LD_LIBRARY_PATH="$PWD/bin/gcro32:${LD_LIBRARY_PATH:-/usr/lib}"
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=16
test ! -e block-fp32-8.log
taskset -c 0-15 bin/bench_openblas_block 0x526600 8 >block-fp32-8.log 2>&1
grep -E '^(TEST|HARMONIC|RUN|GCRO|REFRESH|DECISION|REJECT )' block-fp32-8.log
