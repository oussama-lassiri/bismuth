#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python3 -B schedule.py A100-schedule.csv
test -x "$HOME/bi-rivals.iGFcScNE/quda-build/tests/invert_test"
mkdir submitted || { echo 'Already staged; check status.sh instead.'; exit 1; }
echo "Status: bash $PWD/status.sh"
submit() {
    local phase=$1
    shift
    job=$(sbatch --parsable --job-name="bi266-$phase" --output="$PWD/$phase-%j.log" "$@")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    echo "$job" > "submitted/$phase"
    echo "Submitted $phase $job"
}
submit prep prep.sbatch
prep=$job
submit diagnostic --dependency="afterok:$prep" --kill-on-invalid-dep=yes gpu.sbatch diagnostic
# A late diagnostic failure does not invalidate a successful rehearsal.
submit rank --dependency="afterok:$prep,afterany:$job" --kill-on-invalid-dep=yes gpu.sbatch rank
