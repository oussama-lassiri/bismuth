#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
test ! -e order.txt
sha256sum --quiet -c heldout.sha256
sha256sum bin/{crest,flow}/lib269_clean.so bin/bench_openblas_clean > engines.sha256
fields=(0x52660b 0x52660c)
for k in 0 1 2; do
    for f in 0 1; do
        id=N${f}l${k}
        t=$((8+8*k))
        arms=(crest flow)
        if (((f+k)%2)); then arms=(flow crest); fi
        for arm in "${arms[@]}"; do
            echo "$id ${fields[f]} $t $arm" >>order.txt
            bash "$src/visit.sh" "$arm" 24 "${fields[f]}" 12 "$id" "$t"
        done
    done
done
sha256sum --quiet -c engines.sha256
