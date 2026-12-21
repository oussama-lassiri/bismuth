#!/bin/bash
set -euo pipefail
# Separate, post-exploration transfer check. Never add these to the six main ratios.
test ! -e 0x526605
sed 's/\[(8, 0x526600), (24, 0x526601), (24, 0x526602)\]/[(24, 0x526605)]/' base/fields.rs > field605.rs
grep -Fq '[(24, 0x526605)]' field605.rs
rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib field605.rs -o bin/fields605
taskset -c 0-3 bin/fields605
for spec in 'Xl -0.33 base shift' 'Xs -0.35 shift base' 'Xc 0.15 base shift'; do
    read -r tag mass a b <<< "$spec"
    for v in "$a" "$b"; do
        degree=8
        if test "$v" = shift; then degree=12; fi
        bash local_visit.sh "$v" 24 0x526605 "$degree" "$tag" 11 "$mass"
    done
done
