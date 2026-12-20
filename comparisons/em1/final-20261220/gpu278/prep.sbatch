#!/bin/bash -l
#SBATCH --account=zim
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
set -eo pipefail
source "$SLURM_SUBMIT_DIR/base/environment.sh"
export GCC=$(command -v gcc)
export MPI_HOME="$EBROOTOPENMPI" MPI_INCLUDE="$EBROOTOPENMPI/include"
old=$HOME/bi-rivals.iGFcScNE
# Use only the original source downloads, never the older shared objects.
(
    cd "$old"
    sha256sum --quiet -c <<'HASHES'
98d244932291506b75c4ae7459af29b1112ea3d2f04660686a925d9ef6634583  eigen.tar.bz2
c8cdc32c03816538ce22781ed72964dc864b2a34a310d3b7104812a5ca2d835d  quda-build/cmake/CPM_0.40.2.cmake
HASHES
)
mkdir -p quda-build/cmake eigen cccl
cp "$old/quda-build/cmake/CPM_0.40.2.cmake" quda-build/cmake/
tar xjf "$old/eigen.tar.bz2" --strip-components=1 -C eigen
git -C "$old/cccl" archive 263dd82a0cb1aa77e1c7b54b53c921a2bba81d0f | tar xf - -C cccl
git init -q quda
git -C quda fetch --no-tags --depth=1 "$old/quda" "$(cat QUDA_REVISION)"
git -C quda checkout -q --detach FETCH_HEAD
test "$(git -C quda rev-parse HEAD)" = "$(cat QUDA_REVISION)"
cmake -S quda -B quda-build -DCMAKE_BUILD_TYPE=Release \
  -DQUDA_GPU_ARCH=sm_80 -DQUDA_MULTIGRID=ON -DQUDA_MPI=ON -DQUDA_ENABLE_MMA=ON \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON -DQUDA_DIRAC_CLOVER=ON \
  -DQUDA_INTERFACE_OPENQCD=ON -DQUDA_BUILD_ALL_TESTS=OFF -DQUDA_INSTALL_ALL_TESTS=OFF \
  -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 -DQUDA_MULTIGRID_NVEC_LIST=6,24,32 \
  -DQUDA_MAX_MULTI_RHS=16 -DQUDA_MULTIGRID_MRHS_LIST=16 \
  -DCPM_CCCL_SOURCE="$PWD/cccl" -DCPM_Eigen_SOURCE="$PWD/eigen"
cmake --build quda-build -j "$SLURM_CPUS_PER_TASK" --target invert_test
bash build.sh cluster
