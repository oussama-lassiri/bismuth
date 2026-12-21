#!/bin/bash
set -euo pipefail
ulimit -c 0
n=${1:-24}
rounds=${2:-3}
root=ab-results
mkdir "$root"
cp "ab-bin/modes$n.log" "$root/modes.log"
for ((r=0;r<rounds;r++)); do
    for mass in light charm; do
        order=(duet replay probe)
        if test "$r" = 1; then order=(probe replay duet); fi
        if test "$r" = 2; then order=(replay probe duet); fi
        for arm in "${order[@]}"; do
            path="$PWD/bin/$arm"
            if [[ $arm = probe ]]; then path="$PWD/ab-bin"; fi
            echo "START $mass spin=$r $arm"
            EXPECT_ENGINE="$path/lib269_clean.so" LD_LIBRARY_PATH="$path:$LD_LIBRARY_PATH" \
                ab-bin/bench_openblas_probe "$n" "$mass" "$arm" "$r" > "$root/$mass-$r-$arm.log"
            echo "CHECKED $mass spin=$r $arm"
        done
    done
done
