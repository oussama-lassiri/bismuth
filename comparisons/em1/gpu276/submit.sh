#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
test ! -e submitted || { bash status.sh; exit 0; }
old=$HOME/bi-rivals.iGFcScNE
receipt=$(python3 -B upstream.py quda --expect "$(cat QUDA_REVISION)" --checkout "$old/quda")
git -C "$old/cccl" cat-file -e '263dd82a0cb1aa77e1c7b54b53c921a2bba81d0f^{commit}'
test -r "$old/eigen.tar.bz2" && test -r "$old/quda-build/cmake/CPM_0.40.2.cmake" || { echo "missing source dependencies"; exit 1; }
python3 -B tests.py
mkdir submitted
printf 'GPU276 synthetic, not group production %s\n%s\n' "$(date -u -Is)" "$receipt" | tee upstream.txt
submit() {
    local phase=$1
    shift
    job=$(sbatch --parsable --job-name="bi276-$phase" --output="$PWD/$phase-%j.log" "$@")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    echo "$job" > "submitted/$phase"
    echo "Submitted $phase $job"
}
submit prep prep.sbatch
prep=$job
for mass in light charm; do
    submit "$mass-0" --time=02:00:00 --dependency="afterok:$prep" --kill-on-invalid-dep=yes gpu.sbatch "$mass" 0
    tune=$job
    limit=01:00:00
    if [[ $mass == light ]]; then limit=02:00:00; fi
    for i in 1 2; do
        submit "$mass-$i" --time="$limit" --dependency="afterok:$tune" --kill-on-invalid-dep=yes gpu.sbatch "$mass" "$i"
    done
done
echo "Status: bash $PWD/status.sh"
