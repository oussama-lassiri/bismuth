#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
set -eo pipefail
source "$SLURM_SUBMIT_DIR/base/environment.sh"
phase=$1
case "$phase" in
    profile) folders=(smoke smoke-charm smoke-light profile) ;;
    rank|slice-charm|slice-light) folders=("$phase") ;;
    *) exit 2 ;;
esac
capture() {
    rc=$?
    set +e
    nvidia-smi -q > "$phase-end.txt"
    find "${folders[@]}" -type f ! -name '*.table' -print0 | sort -z | xargs -0 -r sha256sum > "$phase.sha256"
    if test "$rc" -ne 0; then echo "INCOMPLETE $phase"; fi
    exit "$rc"
}
trap capture EXIT
sha256sum --quiet -c build.sha256
nvidia-smi -q > "$phase-start.txt"
nvidia-smi --query-gpu=name,uuid,memory.free,memory.total,driver_version --format=csv
unset LOCAL_MPICH
export REQUIRE_A100=1
if test -z "${SLURM_JOB_END_TIME:-}"; then
    SLURM_JOB_END_TIME=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
    export SLURM_JOB_END_TIME
fi
for exe in bin/bench_openblas_{clean,profile,slice} bin/paired_quda; do
    file="$phase-${exe##*/}.ldd"
    ldd "$exe" > "$file" 2>&1
    if grep 'not found' "$file"; then exit 1; fi
    test "$(awk '$1=="libstdc++.so.6" {print $3; exit}' "$file")" -ef "$EXPECT_CXX"
    awk '$3 ~ /^\// {print $3}' "$file" | sort -u | xargs -r sha256sum > "$file.sha256"
done
if test "$phase" = profile; then
    python3 -u screen.py smoke
    python3 -u slices.py charm small
    python3 -u slices.py light small
    python3 -B checks.py
    python3 -u screen.py profile
elif test "$phase" = rank; then
    python3 -u screen.py rank
else
    python3 -u slices.py "${phase#slice-}"
fi
echo "PASS $phase"
