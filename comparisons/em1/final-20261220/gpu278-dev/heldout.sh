#!/bin/bash
# heldout.sh h1n1 em1-t48 : wait for one saved configuration, check it, compute and check its eigenvectors. No solver is run on it.
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath -m "../em1field/heldout/h1/cnfg/$1") name=$2
until [[ -s $src && $(stat -c %s "$src") == 382205976 ]] && (($(date +%s) - $(stat -c %Y "$src") > 20)); do
  pgrep -f 'heldout/h1/h1\.in' > /dev/null || { [[ -s $src ]] || { echo "HMC stopped without $1"; exit 1; }; }
  sleep 20
done
python3 ../em1field/tools/checkcnfg.py "$src" | tee "logs/cnfg-$name.log"
ln -sfn "$src" "fields/$name"
export RAYON_NUM_THREADS=8
taskset -c 24-31 nice -n 5 ../laph/bin/laph "fields/$name" 24 200 "basis/$name" 8 > "logs/laph-$name.log" 2>&1
taskset -c 24-31 nice -n 5 ../laph/bin/check_laph "fields/$name" 24 200 "basis/$name" 8 4 > "logs/check-$name.log" 2>&1
grep -Fx PASS "logs/check-$name.log"
sha256sum "fields/$name" | sed 's|fields/||' | tee -a work/in24.txt
sha256sum "basis/$name" | sed 's|basis/|laph-|' | tee -a work/in24.txt
echo "READY $name $(date +%T)"
