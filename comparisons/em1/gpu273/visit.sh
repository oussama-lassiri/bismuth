#!/bin/bash
set -eu
variant=$1; n=$2; field=$3; degree=$4; id=$5; t=$6; mass=${7:--0.33}
if [ "$variant" != base ]; then export LD_LIBRARY_PATH=$PWD/bin/$variant:${LD_LIBRARY_PATH:-/usr/lib}; fi
export EXPECT_ENGINE=$PWD/bin/$variant/lib269_clean.so
if [ "$variant" = base ]; then export EXPECT_ENGINE=$PWD/bin/lib269_clean.so;fi
log=$id-$variant-$degree.log
test ! -e "$log"
taskset -c 0-15 bin/bench_openblas_clean "$field" "$n" "$mass" "$id" "$t" GPU"$degree" 16 pinned device >"$log" 2>&1 || { tail -c 700 "$log";exit 1; }
python3 - "$log" <<'PY'
import sys,json
for l in open(sys.argv[1]):
 if l.startswith('DELIVERY '):
    x=json.loads(l[9:]);print(sys.argv[1],x['id'], x['mv'], x['rst'], x['switches'],round(x['delivery_ms']/16,4),max(x['cpu']))
PY
