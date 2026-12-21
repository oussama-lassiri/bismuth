#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
source "$SLURM_SUBMIT_DIR/environment.sh"
phase=$1
case "$phase" in diagnostic|rank) ;; *) exit 2 ;; esac
capture() {
    rc=$?
    set +e
    nvidia-smi -q > "$phase-end.txt"
    find "$phase" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$phase.sha256"
    if test "$rc" -ne 0; then echo "INCOMPLETE $phase"; fi
    exit "$rc"
}
trap capture EXIT
sha256sum --quiet -c build.sha256
nvidia-smi -q > "$phase-start.txt"
nvidia-smi --query-gpu=name,uuid,memory.free,memory.total,driver_version --format=csv
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
export DEVICE="$(hostname):${CUDA_VISIBLE_DEVICES:-unset}"
unset LOCAL_MPICH
export REQUIRE_A100=1
if test -z "${SLURM_JOB_END_TIME:-}"; then
    SLURM_JOB_END_TIME=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
    export SLURM_JOB_END_TIME
fi
for exe in bin/bench_openblas_clean bin/bench_openblas_timed bin/paired_quda; do
    launch=()
    if test "$exe" = bin/paired_quda; then
        launch=(mpirun -np 1 --bind-to none env "LD_LIBRARY_PATH=$LD_LIBRARY_PATH")
    fi
    file="$phase-${exe##*/}.ldd"
    "${launch[@]}" ldd "$exe" > "$file" 2>&1
    if grep 'not found' "$file"; then exit 1; fi
    test "$(awk '$1=="libstdc++.so.6" {print $3; exit}' "$file")" -ef "$EXPECT_CXX"
    awk '$3 ~ /^\// {print $3}' "$file" | sort -u | xargs -r sha256sum > "$file.sha256"
done
if test "$phase" = diagnostic; then
    python3 -u run.py smoke
    find smoke -type f -print0 | sort -z | xargs -0 -r sha256sum > smoke.sha256
    touch smoke.ok
else
    test -f smoke.ok || { echo 'No successful rehearsal. Not ranking.'; exit 1; }
    sha256sum --quiet -c smoke.sha256
fi
python3 -u run.py "$phase"
