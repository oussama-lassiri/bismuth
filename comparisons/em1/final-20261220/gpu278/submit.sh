#!/bin/bash
# Submit once. Rerunning after a partial submission only adds the missing jobs.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python3 -B tests.py
old=$HOME/bi-rivals.iGFcScNE
test "$(git -C "$old/quda" rev-parse HEAD)" = "$(cat QUDA_REVISION)" || git -C "$old/quda" cat-file -e "$(cat QUDA_REVISION)^{commit}"
git -C "$old/cccl" cat-file -e '263dd82a0cb1aa77e1c7b54b53c921a2bba81d0f^{commit}'
test -r "$old/eigen.tar.bz2" && test -r "$old/quda-build/cmake/CPM_0.40.2.cmake" || { echo "missing source dependencies"; exit 1; }
# The pinned QUDA revision is the one raced in GPU276. Record where upstream is now; do not stop for it.
{ date -u -Is; python3 -B upstream.py quda || echo "upstream not reachable"; } > upstream.txt 2>&1
for f in em1-t30 em1-t48 em1-t58; do
    test -s "$f" || { echo "Missing gauge field $f: upload gpu278-fields.tar first"; exit 1; }
done
grep -E ' em1-t(30|48|58)$' inputs24.sha256 | sha256sum --quiet -c -
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
if test "$free" -lt 60; then echo "Only $free GB free here; the inputs and tables need about 45 GB"; exit 1; fi
# Every job shape is checked by the scheduler before anything is queued.
sbatch --test-only prep.sbatch
sbatch --test-only gpu.sbatch em1 0
sbatch --test-only breakdown.sbatch
mkdir -p submitted
submit() {
    local phase=$1
    shift
    if test -s "submitted/$phase"; then job=$(cat "submitted/$phase"); echo "Already submitted $phase $job"; return; fi
    job=$(sbatch --parsable --job-name="bi278-$phase" --output="$PWD/$phase-%j.log" "$@")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    echo "$job" > "submitted/$phase"
    echo "Submitted $phase $job"
}
submit prep prep.sbatch
prep=$job
for case in em1 light charm; do
    submit "$case-0" --dependency="afterok:$prep" --kill-on-invalid-dep=yes gpu.sbatch "$case" 0
    tune=$job
    for i in 1 2; do
        submit "$case-$i" --dependency="afterok:$tune" --kill-on-invalid-dep=yes gpu.sbatch "$case" "$i"
    done
done
# Unscored and independent: nothing waits for it.
submit breakdown --dependency="afterok:$prep" --kill-on-invalid-dep=yes breakdown.sbatch
echo "Status: bash $PWD/status.sh"
