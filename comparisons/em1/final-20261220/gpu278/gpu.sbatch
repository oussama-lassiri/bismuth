#!/bin/bash -l
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -eo pipefail
source "$SLURM_SUBMIT_DIR/base/environment.sh"
case=$1
idx=$2
phase=$case-$idx
[[ $case =~ ^(em1|light|charm)$ && $idx =~ ^[012]$ ]]
root=a100-$phase
unset LOCAL_MPICH
export REQUIRE_A100=1
trap 'rc=$?; if test "$rc" -ne 0; then echo "INCOMPLETE $phase"; fi' EXIT
sha256sum --quiet -c build.sha256
if [[ $idx != 0 ]]; then sha256sum --quiet -c "$case-0.sha256"; fi
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
nvidia-smi -q > "$phase-start.txt"
ldd bin/bench_openblas_slice > "$phase.ldd"
if grep 'not found' "$phase.ldd"; then exit 1; fi
for lib in libquda.so libquda_test.so; do
    path=$(awk -v key="$lib" '$1==key {print $3}' "$phase.ldd")
    test "$path" -ef "$QUDA_BUILD/lib/$lib" || test "$path" -ef "$QUDA_BUILD/tests/$lib"
done
awk '$3 ~ /^\// {print $3}' "$phase.ldd" | sort -u | xargs -r sha256sum > "$phase.libs"
python3 -u experiment.py run "$case" "$idx"
python3 -B experiment.py replay "$case" "$idx"
nvidia-smi -q > "$phase-end.txt"
find "$root" -type f ! -name '*.table' -print0 | sort -z | xargs -0 sha256sum > "$phase.sha256"
echo "PASS $phase"
