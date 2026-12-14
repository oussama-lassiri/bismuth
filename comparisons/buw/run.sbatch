#!/bin/bash
#SBATCH --job-name=bismuth-cpu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit from the extracted kit directory}"
# Load site-provided tools before submission. No changes to system settings.
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores python3 -B run.py "$@"
