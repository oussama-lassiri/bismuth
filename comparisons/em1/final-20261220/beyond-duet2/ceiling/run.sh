#!/bin/bash
# Ceiling runs: CPU only, cores 16-23, low priority.
cd "$(dirname "$0")/.."
R=../gpu277/race
run(){ local tag=$1; shift; nice -n 10 taskset -c 16-23 ./bin/ceiling "$@" logs/h-$tag.txt > logs/c-$tag.out 2>&1; tail -1 logs/c-$tag.out | sed "s/^/$tag: /"; }
E="$R/fields/em1-t30 -0.23210248681235912 1.9095187"
L="$R/rehearse24/gpu278/0x526601 -0.33 1.769"
C="$R/rehearse24/gpu278/0x526601 0.15 1.769"
run em1-rand-p0 $E 110 rand 0
run em1-rand-p4 $E 80 rand 4
run em1-rand-p8 $E 80 rand 8
run em1-rand-p16 $E 80 rand 16
BASIS=$R/basis/em1-t30 run em1-laph0-p0 $E 110 laph:0:0 0
BASIS=$R/basis/em1-t30 run em1-laph199-p0 $E 110 laph:199:2 0
run light-rand-p0 $L 230 rand 0
run light-rand-p8 $L 120 rand 8
run light-rand-p16 $L 120 rand 16
run charm-rand-p0 $C 50 rand 0
run charm-rand-p8 $C 50 rand 8
echo ALL DONE
