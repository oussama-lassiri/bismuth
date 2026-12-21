#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# != 1 || $1 != --screen-only ]]; then
    echo 'HOLD: GPU275 has one QUDA setting per mass on synthetic inputs. Not a best-rival or Knechtli production comparison.' >&2
    exit 2
fi
sha256sum --quiet -c SHA256SUMS
test -x "$HOME/bi-rivals.iGFcScNE/quda-build/tests/invert_test" || { echo 'GPU266 QUDA build missing'; exit 1; }
test ! -e submitted || { echo 'Already staged; check status.sh instead.'; exit 1; }
receipt=$(python3 -B upstream.py quda --expect "$(cat QUDA_REVISION)" --checkout "$HOME/bi-rivals.iGFcScNE/quda")
mkdir submitted || { echo 'Already staged; check status.sh instead.'; exit 1; }
printf 'SCREEN_ONLY %s\n%s\n' "$(date -u -Is)" "$receipt" | tee upstream.txt
echo "Status: bash $PWD/status.sh"
submit() {
    local phase=$1
    shift
    job=$(sbatch --parsable --job-name="bi275-$phase" --output="$PWD/$phase-%j.log" "$@")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    echo "$job" > "submitted/$phase"
    echo "Submitted $phase $job"
}
submit prep prep.sbatch
prep=$job
for phase in slice-light slice-charm; do
    submit "$phase" --dependency="afterok:$prep" --kill-on-invalid-dep=yes gpu.sbatch "$phase"
done
