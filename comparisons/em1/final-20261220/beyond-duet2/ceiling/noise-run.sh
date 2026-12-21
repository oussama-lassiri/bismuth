#!/bin/bash
# Rounding tolerance of the correction loop: CPU only, one core per run, low priority.
cd "$(dirname "$0")/.."
R=../gpu277/race
E="$R/fields/em1-t30 -0.23210248681235912 1.9095187"
L="$R/rehearse24/gpu278/0x526601 -0.33 1.769"
i=16
go(){ local tag=$1; shift; BASIS=$R/basis/em1-t30 nice -n 10 taskset -c $i ./bin/noise "$@" > logs/n-$tag.out 2>&1 & i=$((i+1)); }
for e in 0 2.4e-4 1e-3 3e-3 1e-2; do go em1-$e $E 2.3 20 .32 0 $e laph:0:0; done
for e in 3e-3 1e-2; do go em1-cap13-$e $E 2.3 13 .32 0 $e laph:0:0; done
for e in 0 3e-3 1e-2; do go light-$e $L 2.625 40 .14 2 $e rand; done
wait
grep -h NOISE logs/n-*.out
echo ALL DONE
