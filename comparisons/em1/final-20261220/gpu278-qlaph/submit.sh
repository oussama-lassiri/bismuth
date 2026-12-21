#!/bin/bash
# On the PLEIADES login node, inside the extracted qlaph-cluster directory:
#   GAUGE=/path/cfg BASIS=/path/basis bash submit.sh
# AFTER=<job id>: GAUGE and BASIS are produced by that job, so wait for it and do not test them now.
# One CPU build job, then two GPU jobs of at most 2 h. Rerunning adds only what is missing.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
: "${GAUGE:?set GAUGE}" "${BASIS:?set BASIS}"
if [[ -z ${AFTER:-} ]]; then test -r "$GAUGE"; test -r "$BASIS"; fi
export GAUGE BASIS TSRC=${TSRC:-12,24,0}
sbatch --test-only build.sbatch
sbatch --test-only run.sbatch
mkdir -p submitted
submit() {
  local name=$1; shift
  if [[ -s submitted/$name ]]; then job=$(cat "submitted/$name"); echo "Already submitted $name $job"; return; fi
  job=$(sbatch --parsable --job-name="qlaph-$name" --output="$PWD/$name-%j.log" "$@"); job=${job%%;*}
  [[ $job =~ ^[0-9]+$ ]]; echo "$job" > "submitted/$name"; echo "Submitted $name $job"
}
submit build build.sbatch
dep=afterok:$job${AFTER:+:$AFTER}
export ONLY KEEP
ONLY="mg-b16 mg-b12 mg-defl-b16 mg4444-b16" KEEP=mg-b16
submit run-mg --dependency="$dep" --kill-on-invalid-dep=yes --export=ALL run.sbatch
ONLY="bicgstab-s-b32 bicgstab-s-b16 gcr-s-b16 mg-b8" KEEP=bicgstab-s-b32
submit run-krylov --dependency="$dep" --kill-on-invalid-dep=yes --export=ALL run.sbatch
