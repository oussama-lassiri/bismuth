#!/bin/bash
# Run only from the isolated gpu271 directory created by bootstrap.sh.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
export EBROOTCUDA=${EBROOTCUDA:-/usr} CXX=${CXX:-g++-12} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=16
"$CXX" -O2 -std=c++17 "$src/test_small.cpp" -l:liblapack.so.3 -o bin/test_small
bin/test_small
bash "$src/test.sh" | tee isolation.log
bash "$src/run_block.sh" 8
bash "$src/run_block.sh" 24
bash "$src/reverse.sh"
bash "$src/check_reverse.sh" | tee conjugate.log
PYTHONPATH=$PWD python3 "$src/audit.py" .
