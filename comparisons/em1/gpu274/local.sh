#!/bin/bash
# From the isolated GPU274 local build. Separate process per method.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
test ! -e local.order
sha256sum 0x52662{4,5} bin/{duet/,flow/,}lib269_clean.so bin/bench_openblas_clean > local.sha256
for k in 0 1 2; do
 for f in 0 1; do
  for m in light charm; do
   key="H$f${m:0:1}$k"
   arms=(base duet); mass=.15; code=6
   if [[ $m == light ]]; then arms=(base flow duet); mass=-.33; code=12; fi
   for ((i=0;i<${#arms[@]};i++)); do
    j=$(( (i+k)%${#arms[@]} ))
    if (( f )); then j=$(( (${#arms[@]}-1-i+k)%${#arms[@]} )); fi
    method=${arms[j]}
    degree=$code
    if [[ $method == base ]]; then degree=8; fi
    field=0x52662$((4+f))
    echo "$key $field $m $method" >>local.order
    bash "$src/../gpu273/visit.sh" "$method" 24 "$field" "$degree" "$key" "$((8+8*k))" "$mass"
   done
  done
 done
done
sha256sum --quiet -c local.sha256
