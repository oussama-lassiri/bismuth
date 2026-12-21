set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module purge
module load 2025 GCC/14.3.0 Rust/1.88.0 OpenMPI/5.0.8 CMake/3.31.8 CUDA/12.9.1
module list
set -u
sha256sum --quiet -c SHA256SUMS
export QUDA_BUILD=$HOME/bi-rivals.iGFcScNE/quda-build
export CXX=g++
export EXPECT_CXX=$(g++ -print-file-name=libstdc++.so.6)
test -f "$EXPECT_CXX"
test ! "$EXPECT_CXX" -ef /lib64/libstdc++.so.6
export LD_LIBRARY_PATH="$(dirname "$EXPECT_CXX"):$PWD/bin:$EBROOTCUDA/lib64:$QUDA_BUILD/lib:$QUDA_BUILD/tests:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=16 OMP_DYNAMIC=false OMP_PROC_BIND=false
export PYTHONDONTWRITEBYTECODE=1
hostname
date -Is
scontrol show job "$SLURM_JOB_ID"
grep Cpus_allowed_list /proc/self/status
ulimit -l
lscpu
