#!/bin/bash
# scan.sh FIELD BASIS N MASS T0 TAG TILES "a cap rate margin" ...
f=$1 b=$2 n=$3 m=$4 t=$5 tag=$6 tiles=$7; shift 7
for c in "$@"; do read a cap rate margin <<<"$c"
  DUET_A=$a DUET_CAP=$cap DUET_RATE=$rate DUET_MARGIN=$margin timeout 300 taskset -c 16-31 bin/bench_openblas_tile $f $n $m $b $t $tag $tiles 2>&1 | python3 -c "
import sys,re
pairs=[]
for l in sys.stdin:
    if m:=re.search(r'pairs=(\d+)',l): pairs.append(int(m[1]))
    if m:=re.search(r'\"tile\":(\d+),\"rc\":(-?\d+),\"switches\":(\d+),\"mv\":(\d+),\"checks\":(\d+),\"worst\":([^,]+),\"inner_ms\":([\d.]+)',l):
        print('[$c] tile',m[1],'rc',m[2],'sw',m[3],'K',m[4],'cycles',int(m[5])-1,'worst',m[6],'ms',m[7],'pairs',pairs); pairs=[]
    if 'CPU check failed' in l or 'CUDA' in l: print(l[:200])"
done
