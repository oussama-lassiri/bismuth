#!/bin/bash
# In an isolated, built GPU274 directory, after the local smoke runs.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
for spec in '12 -0.33' '6 0.15'; do
    read -r degree mass <<<"$spec"
    sed -e "s/op,12/op,$degree/;s/ctx,12/ctx,$degree/;s/8,-0.33/8,$mass/" \
        "$src/../gpu273/bench_openblas_limits.cpp" > bin/bench_openblas_limits.cpp
    sed -e 's/bin\/flow/bin\/duet/g' -e 's|"$src/bench_openblas_limits.cpp"|bin/bench_openblas_limits.cpp|' \
        "$src/../gpu273/limits.sh" | bash
done
