#!/bin/bash -l
#SBATCH --account=zim
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -eo pipefail
source "$SLURM_SUBMIT_DIR/base/environment.sh"
trap 'rc=$?; if test "$rc" -ne 0; then echo "INCOMPLETE ab-build"; fi' EXIT
sha256sum --quiet -c build.sha256
sha256sum --quiet -c inputs24.sha256
mkdir ab-bin
bash ablation/compile.sh
ab-bin/modes 0x526601 ab-bin/modes24 | tee ab-bin/modes24.log
find ab-bin -type f -print0 | sort -z | xargs -0 sha256sum > ab-build.sha256
echo 'PASS ab-build'
