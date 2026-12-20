#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --job-name=bi-campaign
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=bi-campaign-%j.log
set -eo pipefail
module purge
module load 2025 GCC/14.3.0 Rust/1.88.0 CUDA/12.9.1
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
work=$(mktemp -d "$PWD/trial.XXXXXXXX")
echo "WORK=$work"
cp -R .cargo src core campaign tests gpu comparisons REVISION SHA256SUMS "$work/"
cd "$work"
sha256sum --quiet -c SHA256SUMS
cat REVISION
hostname
date -Is
rustc -Vv
nvcc --version
out="$work/target/rsi/supervisor"
export ARCH=sm_80 CARGO_TARGET_DIR="$work/core/target" CARGO_BUILD_JOBS=6
export LD_LIBRARY_PATH="$out:$EBROOTCUDA/lib64:${LD_LIBRARY_PATH:-}"
bash comparisons/supervisor/run.sh --build-only
if [[ $SLURM_JOB_NUM_NODES == 1 ]]; then
    srun --cpu-bind=cores "$out/bench_openblas" --campaign --medium --compare
    srun --cpu-bind=cores "$out/bench_openblas" --campaign-wide --compare
else
    # Same program and fresh private filesystem on all participating nodes.
    mkdir shared
    srun --cpu-bind=cores --output="$work/rank-%t.log" "$out/bench_openblas" --campaign-wide --cluster "$work/shared"
    cat rank-*.log
    awk -v ranks="$SLURM_JOB_NUM_NODES" '
      /^CAMPAIGN gpu=/ {
        split($2,g,"="); split($3,c,"="); split($5,r,"=")
        gpu+=g[2]; cpu+=c[2]; reads+=r[2]
      }
      /^CAMPAIGN PASS$/ {passed++}
      END {exit !(passed==ranks && gpu==9 && cpu==5 && reads==14*(ranks-1))}
    ' rank-*.log
fi
echo 'CAMPAIGN COMPLETE: generated inputs; not a rival comparison'
