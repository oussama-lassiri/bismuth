#!/bin/bash
# Submit once, behind every race job that is still queued or running, so the race is not disturbed.
# The complete-solver stage reads a built GPU278 folder: the finished pilot if it is still there, else the final race.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
if test -s submitted; then echo "Already submitted: job $(cat submitted)"; exit 0; fi
PILOT=$HOME/gpu278pilot-ec5a1f84862e3ac7/gpu278
FINAL=$HOME/gpu278-d8a044ad3159dd04/gpu278
built() {
    test -x "$1/bin/bench_openblas_slice" && test -f "$1/bin/duet2/lib269_clean.so" && test -f "$1/bin/profile2/lib269_clean.so" &&
        test -s "$1/em1-t30" && test -e "$1/laph-em1-t30" && test -s "$1/0x526601" && test -e "$1/basis24"
}
base=
for d in "$PILOT" "$FINAL"; do if built "$d"; then base=$d; break; fi; done
if test -z "$base"; then
    if test -s "$FINAL/submitted/prep"; then
        base=$FINAL # queued: its build finishes before this job may start
    else
        echo "No built GPU278 folder found (pilot or final race). Submit the race first, then paste this block again."
        exit 1
    fi
fi
mine=$(squeue -h -u "$USER" -o %i | sort -u)
wait_for=$(cat "$FINAL"/submitted/* "$FINAL"/../qlaph-cluster/submitted/* 2> /dev/null | sort -u | grep -Fx -f <(echo "$mine") | paste -sd: - || true)
dep=()
if test -n "$wait_for"; then dep=(--dependency="afterany:$wait_for"); echo "Starts after race jobs $wait_for"; fi
sbatch --test-only lab.sbatch
echo "$base" > race-folder
job=$(sbatch --parsable --job-name=enginelab --output="$PWD/lab-%j.log" "${dep[@]}" lab.sbatch)
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
echo "$job" > submitted
echo "Submitted enginelab $job, complete-solver stage reads ~/${base#"$HOME"/}"
