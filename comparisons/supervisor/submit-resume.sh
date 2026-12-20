#!/usr/bin/env bash
# From the extracted kit root. One array, one bounded repair/verification job.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
sha256sum --quiet -c SHA256SUMS
if [[ $# != 1 && $# != 6 ]]; then
    echo "Usage: bash comparisons/supervisor/submit-resume.sh STORE [GAUGE BASIS N M0 CSW]" >&2
    exit 2
fi
mkdir -p "$1"
store=$(realpath "$1")
shift
if [[ $# == 5 ]]; then
    test -r "$1" && test -r "$2" || exit 2
    set -- "$(realpath "$1")" "$(realpath "$2")" "$3" "$4" "$5"
fi
workers=${WORKERS:-2}
[[ $workers =~ ^[1-9][0-9]*$ ]] || exit 2
# Never retire active work on a clock. If a previous repair itself died,
# let Slurm fence it before any new member can reclaim its records.
previous=()
dependencies=()
for record in "$store"/wave-*.job; do
    [[ -f $record ]] || continue
    read -r wave id count < "$record"
    [[ $wave =~ ^[a-zA-Z0-9]+$ && $id =~ ^[0-9]+$ && $count =~ ^[1-9][0-9]*$ ]] || exit 2
    [[ ! -e "$store/retired-$wave" ]] || continue
    active=$(squeue -h -u "$USER" -o "%F")
    states=$(sacct -nX -P -j "$id" -o JobID,State)
    # Require exactly the expected terminal rows; otherwise let Slurm
    # resolve the dependency (an unknown job will fail submission).
    if ! grep -Fxq "$id" <<<"$active" && awk -F'|' -v count="$count" -v id="$id" '
        $1 ~ ("^" id "(_[0-9]+)?$") && $2 ~ /^(COMPLETED|FAILED|TIMEOUT|CANCELLED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE)( |$)/ {done[$1]=1}
        END {if(count==1 && done[id]) exit 0; for(i=0;i<count;i++) if(!done[id "_" i]) exit 1}
    ' <<<"$states"; then
        : > "$store/retired-$wave"
    else
        previous+=("$wave")
        dependencies+=(":$id")
    fi
done
prior=-
wait_for=
options=()
if ((${#previous[@]})); then
    prior=$(IFS=,; echo "${previous[*]}")
    wait_for=$(IFS=; echo "${dependencies[*]}")
    options+=("--dependency=afterany$wait_for")
fi
script=comparisons/supervisor/resume.sbatch
worker=$(mktemp -d "$store/XXXXXXXXXXXX")
worker=${worker##*/}
finish=$(mktemp -d "$store/XXXXXXXXXXXX")
finish=${finish##*/}
array=$(sbatch --parsable --array="0-$((workers-1))" "${options[@]}" \
    --output="$store/worker-%A_%a.log" "$script" "$store" "$worker" "$prior" produce "$@")
array=${array%%;*}
echo "$worker $array $workers" > "$store/wave-$worker.job"
echo "Worker array $array; records and logs: $store"
# afterany, not afterok: recovery must run even on a killed worker.
if [[ $prior == - ]]; then prior=$worker; else prior="$prior,$worker"; fi
final=$(sbatch --parsable --dependency="afterany:$array$wait_for" \
    --output="$store/final-%j.log" "$script" "$store" "$finish" "$prior" final "$@")
final=${final%%;*}
echo "$finish $final 1" > "$store/wave-$finish.job"
echo "Repair and verification $final; look for COMPLETE in $store/final-$final.log"
