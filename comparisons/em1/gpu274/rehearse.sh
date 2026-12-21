#!/bin/bash
# Local MPICH install; set QUDA_BUILD, CXX, EBROOTCUDA, LD_LIBRARY_PATH and EXPECT_CXX.
# From an isolated GPU274 extraction; reserve only 16 logical CPUs for verification.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
export LOCAL_MPICH=1 OMP_THREAD_LIMIT=16 OMP_NUM_THREADS=1 OMP_DYNAMIC=false OMP_PROC_BIND=false
export PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
if [[ ! -e build.sha256 ]]; then
    taskset -c 16-23 bash build.sh
fi
sha256sum --quiet -c build.sha256
for mass in charm light; do
    taskset -c 0-15 python3 -u challenge.py "$mass" smoke
    taskset -c 0-15 python3 -u slices.py "$mass" small
    python3 -B regression.py "$mass"
    python3 -B challenge.py "$mass" smoke replay
    python3 -B slices.py "$mass" small replay
done
bash "$src/check.sh"
