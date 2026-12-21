#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# Unscored research job. Reads the race folder, writes only here. Cannot change a race verdict.
set -eo pipefail
umask 077
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
module purge
module load 2025 GCC/14.3.0 Rust/1.88.0 OpenMPI/5.0.8 CMake/3.31.8 CUDA/12.9.1
set -u
sha256sum --quiet -c SHA256SUMS
RACE=$(cat race-folder)
export QUDA_BUILD=$RACE/quda-build CXX=g++
export EXPECT_CXX=$(g++ -print-file-name=libstdc++.so.6)
test -f "$EXPECT_CXX"
export LD_LIBRARY_PATH="$(dirname "$EXPECT_CXX"):$RACE/bin:$EBROOTCUDA/lib64:$QUDA_BUILD/lib:$QUDA_BUILD/tests:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=16 OMP_DYNAMIC=false OMP_PROC_BIND=false PYTHONDONTWRITEBYTECODE=1
hostname; date -Is
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv,noheader | sed 's/^/CARD /'
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100
bash run.sh "$RACE" 24 "out-$SLURM_JOB_ID"
echo "LAB DONE"
