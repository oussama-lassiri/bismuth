#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
test -x "$HOME/bi-rivals.iGFcScNE/quda-build/tests/invert_test" || { echo 'GPU266 QUDA build missing'; exit 1; }
mkdir submitted || { echo 'Already staged; check status.sh instead.'; exit 1; }
echo "Status: bash $PWD/status.sh"
submit() {
    local phase=$1
    shift
    job=$(sbatch --parsable --job-name="bi269-$phase" --output="$PWD/$phase-%j.log" "$@")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    echo "$job" > "submitted/$phase"
    echo "Submitted $phase $job"
}
submit prep prep.sbatch
submit profile --dependency="afterok:$job" --kill-on-invalid-dep=yes gpu.sbatch profile
submit rank --dependency="afterok:$job" --kill-on-invalid-dep=yes gpu.sbatch rank
rank=$job
submit slice-charm --dependency="afterok:$rank" --kill-on-invalid-dep=yes gpu.sbatch slice-charm
submit slice-light --dependency="afterok:$rank" --kill-on-invalid-dep=yes gpu.sbatch slice-light
