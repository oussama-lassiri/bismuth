#!/bin/bash -l
#SBATCH --account=zim
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
source "$SLURM_SUBMIT_DIR/environment.sh"
time bash build.sh
echo 'PREP PASS'
