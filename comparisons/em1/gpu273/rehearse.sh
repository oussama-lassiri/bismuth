#!/bin/bash
# Run only from a new extraction. Same binaries, tiny field and basis only.
set -euo pipefail
export LD_LIBRARY_PATH=$PWD/bin:$QUDA_BUILD/lib:$QUDA_BUILD/tests:${LD_LIBRARY_PATH:-}
export LOCAL_MPICH=1 OMP_THREAD_LIMIT=16 OMP_NUM_THREADS=1 OMP_DYNAMIC=false OMP_PROC_BIND=false
export EXPECT_CXX=$("$CXX" -print-file-name=libstdc++.so.6) PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
sed -e 's|^bin/fields$|bin/fields tiny|' -e '/^bin\/basis 24$/d' -e 's/basis8 basis24/basis8/' build.sh | taskset -c 16-19 bash
sha256sum --quiet -c build.sha256
for args in 'challenge.py smoke' 'slices.py light small' 'regression.py' 'challenge.py smoke replay' 'slices.py light small replay'; do
    taskset -c 0-15 python3 -u $args
done
