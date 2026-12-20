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
case "$phase" in slice-light|slice-charm) ;; *) exit 2;; esac
mass=${phase#slice-}
folders=("$phase")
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
for exe in bin/bench_openblas_slice; do
    file="$phase-${exe##*/}.ldd"
    ldd "$exe" > "$file" 2>&1
    if grep 'not found' "$file"; then exit 1; fi
    test "$(awk '$1=="libstdc++.so.6" {print $3; exit}' "$file")" -ef "$EXPECT_CXX"
    awk '$3 ~ /^\// {print $3}' "$file" | sort -u | xargs -r sha256sum > "$file.sha256"
done
sha256sum -c original.sha256
python3 -u check.py 24 screen "$mass"
python3 -B check.py 24 replay "$mass" > "$phase/verified.txt"
python3 -B guard_tests.py "$mass"
echo "PASS $phase"
