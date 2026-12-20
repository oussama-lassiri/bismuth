#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --job-name=bi-resume
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:59:00
set -eo pipefail
module purge
module load 2025 GCC/14.3.0 Rust/1.88.0 CUDA/12.9.1
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
store=$1
export BISMUTH_WAVE=$2
prior=$3
phase=$4
shift 4
# Only submit-resume.sh sets prior, paired with an afterany dependency.
if [[ $prior != - ]]; then
    IFS=, read -ra retired <<<"$prior"
    for token in "${retired[@]}"; do
        [[ $token =~ ^[a-zA-Z0-9]+$ && $token != "$BISMUTH_WAVE" ]] || exit 2
        : > "$store/retired-$token"
    done
fi
work=$(mktemp -d "$store/$BISMUTH_WAVE/build.XXXXXXXX")
cp -R .cargo src core campaign tests gpu comparisons REVISION SHA256SUMS "$work/"
cd "$work"
sha256sum --quiet -c SHA256SUMS
cat REVISION
hostname
date -Is
out="$work/target/rsi/supervisor"
export ARCH=sm_80 CARGO_TARGET_DIR="$work/target/build" CARGO_BUILD_JOBS=6
export LD_LIBRARY_PATH="$out:$EBROOTCUDA/lib64:${LD_LIBRARY_PATH:-}"
bash comparisons/supervisor/run.sh --build-only
hardware=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort -u)
[[ -n $hardware ]] || exit 2
export BISMUTH_PLATFORM="$hardware/$(sha256sum SHA256SUMS)/$(nvcc --version)/$ARCH"
export CAMPAIGN_SECONDS=$((3150-SECONDS))
((CAMPAIGN_SECONDS > 0)) || exit 1
command=(srun --cpu-bind=cores "$out/bench_openblas" --checkpoint)
if [[ $phase == final ]]; then
    if "${command[@]}" verify "$store" "$@"; then exit 0; else status=$?; fi
    if ((status != 3)); then exit "$status"; fi
    echo "First verification failed. Repairing incomplete or invalid records."
    export CAMPAIGN_SECONDS=$((3000-SECONDS))
    ((CAMPAIGN_SECONDS > 0)) || exit 1
elif [[ $phase != produce ]]; then
    exit 2
fi
"${command[@]}" produce "$store" "$@"
if [[ $phase == final ]]; then
    "${command[@]}" verify "$store" "$@"
fi
