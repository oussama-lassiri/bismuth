#!/bin/bash
# run-tile.sh ENGINE em1|light|charm TILES [FIELD] [T] [Z] : one engine on a few 16-input tiles. Caller holds gpu.lock.
G=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277; R=$G/race; K=$R/kit; M=$R/rehearse24/gpu278
B=$(cd "$(dirname "$0")" && pwd)
v=$1 mode=$2 tiles=$3 field=${4:-} t=${5:-24} z=${6:-3}
case "$mode" in
 em1) f=$R/fields/${field:-em1-t30}; m=-0.23210248681235912; b=$R/basis/${field:-em1-t30}; tag=10; csw=1.9095187 ;;
 light) f=$M/${field:-0x526601}; b=$M/basis24; csw=1.769; tag=12; m=-.33 ;;
 charm) f=$M/${field:-0x526601}; b=$M/basis24; csw=1.769; tag=6; m=.15 ;;
esac
path=$B/bin/$v
EXPECT_ENGINE=$path/lib269_clean.so DUET_CHUNKS=$z CSW=$csw LD_LIBRARY_PATH=$path:$LD_LIBRARY_PATH timeout 600 taskset -c 0-15 "$K/bin/bench_openblas_tile" "$f" 24 "$m" "$b" "$t" "$tag" "$tiles"
