#!/bin/bash
#SBATCH --job-name=bismuth-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --mem=10G
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c --quiet SHA256SUMS
umask 077
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -e build ]; then bash build.sh; fi
if [ "${1:-}" = build ]; then exit 0; fi
sha256sum -c build/binaries.sha256
srun --exact -n1 -c "$SLURM_CPUS_PER_TASK" --cpu-bind=cores python3 run.py "$@"
