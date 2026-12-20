#!/bin/bash -l
#SBATCH --account=zim
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:55:00
set -eo pipefail
module purge
module load 2025 GCC/14.3.0 OpenMPI/5.0.8 Rust/1.88.0
set -u
umask 077
bundle=$SLURM_SUBMIT_DIR
job=$1
base=$HOME/bi-rivals.iGFcScNE
# Stop after a complete round rather than run into the time limit.
export BI_LIMIT_S=2700 BI_SIZE=cluster MPI_INCLUDE="$EBROOTOPENMPI/include"
cd "$bundle"
sha256sum --quiet -c SHA256SUMS
mkdir -p runs
work=$(mktemp -d "$bundle/runs/$job.XXXXXXXX")
cd "$work"
echo "WORK=$work JOB=$SLURM_JOB_ID"
hostname
date -Is
rustc -V
mpicc --version | head -1
lscpu
cat /sys/kernel/mm/transparent_hugepage/enabled
mkdir cnfg
if [[ $job == em1like ]]; then
    ln -s "$bundle/../em1-t38" cnfg/Em1Per_n1
else
    ln -s "$base/pair.yB2FmHhY/cnfg/Em1Per_n1" cnfg/Em1Per_n1
fi
bash "$bundle/run.sh" "$job" "$base/openQCD-2.4.3.tar.gz"
