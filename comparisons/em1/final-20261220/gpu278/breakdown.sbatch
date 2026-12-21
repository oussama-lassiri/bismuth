#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:40:00
# Unscored: kernel time per block count and per solver stage. Cannot change a verdict.
set -eo pipefail
source "$SLURM_SUBMIT_DIR/base/environment.sh"
unset LOCAL_MPICH
export REQUIRE_A100=1
sha256sum --quiet -c build.sha256
bash breakdown.sh 24
echo "PASS breakdown"
