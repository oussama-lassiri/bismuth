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
trap 'rc=$?; if test "$rc" -ne 0; then echo "INCOMPLETE ab-screen"; fi' EXIT
sha256sum --quiet -c build.sha256 ab-build.sha256 inputs24.sha256
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
bash ablation/run.sh
python3 -B ablation/report.py
find ab-results -type f -print0 | sort -z | xargs -0 sha256sum > ab-screen.sha256
echo 'PASS ab-screen'
