#!/bin/bash -l
# Build OpenBLAS 0.3.28 (cblas only), QUDA c1224c5 (quda_laph configuration) and quda_laph
# develop e74c74b (+ patches/) inside the extracted qlaph-cluster directory. No internet needed.
# Submit from that directory:  sbatch build.sbatch      (or bash submit.sh)
#SBATCH --job-name=qlaph-build
#SBATCH --account=zim
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=build-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -z ${QLAPH_DRYRUN:-} && -z ${QLAPH_NOMODULE:-} ]]; then
  module purge
  module load 2025 GCC/14.3.0 OpenMPI/5.0.8 CMake/3.31.8 CUDA/12.9.1
  module list
  source ./libpath.sh
fi
set -u
umask 022
top=$PWD jobs=${SLURM_CPUS_PER_TASK:-16}
MAXRHS=${MAXRHS:-32} MRHS=${MRHS:-16,32}
date -Is; hostname
sha256sum --quiet -c SHA256SUMS
nvcc --version | tail -2; gcc --version | head -1; mpicxx --showme 2>/dev/null || true; cmake --version | head -1
run() { echo "+ $*"; [[ -n ${QLAPH_DRYRUN:-} ]] || "$@"; }

mkdir -p sources
for t in quda-c1224c5 cccl-263dd82 quda_laph-e74c74b; do
  [[ -d sources/${t%%-*} ]] || tar -C sources -xzf src/$t.tar.gz
done
[[ -d sources/eigen ]] || { mkdir -p sources/eigen; tar -C sources/eigen --strip-components=1 -xjf src/eigen.tar.bz2; }
[[ -d sources/OpenBLAS-0.3.28 ]] || tar -C sources -xzf src/OpenBLAS-0.3.28.tar.gz

# 1. OpenBLAS: only the CBLAS level-1 routines are used by quda_laph (zaxpy, zdotc, ...).
if [[ ! -f openblas/lib/libopenblas.so && -z ${QLAPH_CONFIGURE_ONLY:-} ]]; then
  run make -C sources/OpenBLAS-0.3.28 -j "$jobs" DYNAMIC_ARCH=1 NO_LAPACK=1 NOFORTRAN=1 USE_OPENMP=0 \
      NUM_THREADS=64 libs shared > openblas-build.log 2>&1
  run make -C sources/OpenBLAS-0.3.28 PREFIX="$top/openblas" NO_LAPACK=1 NOFORTRAN=1 install >> openblas-build.log 2>&1
fi

# 2. QUDA c1224c5 with everything quda_laph needs (CUDA 12.9 -> large kernel args -> 32 RHS per kernel).
mkdir -p quda-build/cmake && cp src/CPM_0.40.2.cmake quda-build/cmake/
run cmake -S sources/quda -B quda-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$top/quda-install" \
  -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_80 \
  -DQUDA_MPI=ON -DQUDA_QMP=OFF -DQUDA_OPENMP=ON -DQUDA_ENABLE_MMA=ON \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON -DQUDA_DIRAC_CLOVER=ON -DQUDA_DIRAC_LAPLACE=ON \
  -DQUDA_CLOVER_DYNAMIC=ON -DQUDA_CLOVER_RECONSTRUCT=ON -DQUDA_MULTIGRID=ON \
  -DQUDA_INTERFACE_QDP=ON -DQUDA_INTERFACE_OPENQCD=ON -DQUDA_INTERFACE_MILC=OFF \
  -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 -DQUDA_MULTIGRID_NVEC_LIST=6,24,32 \
  -DQUDA_MAX_MULTI_RHS="$MAXRHS" -DQUDA_MULTIGRID_MRHS_LIST="$MRHS" -DQUDA_MAX_MULTI_BLAS_N=9 \
  -DQUDA_BUILD_SHAREDLIB=ON -DBUILD_SHARED_LIBS=ON -DQUDA_BUILD_ALL_TESTS=OFF -DQUDA_INSTALL_ALL_TESTS=OFF \
  -DQUDA_BACKWARDS=OFF -DQUDA_DOWNLOAD_USQCD=OFF -DQUDA_QIO=OFF \
  -DCPM_CCCL_SOURCE="$top/sources/cccl" -DCPM_Eigen_SOURCE="$top/sources/eigen"
[[ -z ${QLAPH_CONFIGURE_ONLY:-} ]] || { echo "CONFIGURE ONLY: stop"; exit 0; }   # local rehearsal knob
run cmake --build quda-build -j "$jobs" > quda-build.log 2>&1 || { tail -40 quda-build.log; exit 1; }
run cmake --install quda-build > quda-install.log 2>&1

# 3. quda_laph develop e74c74b + patches (C++20 only, see patches/).
if [[ ! -e sources/quda_laph/.patched ]]; then
  for p in patches/*.patch; do (cd sources/quda_laph && patch -p1 --forward < "$top/$p"); done
  touch sources/quda_laph/.patched
fi
grep -q 'CMAKE_CXX_STANDARD 20' sources/quda_laph/source/CMakeLists.txt
run cmake -S sources/quda_laph/source -B quda_laph-build -DARCH=PARALLEL -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_FLAGS="-O3 -fopenmp -I$top/quda-install/include/targets/cuda -I$top/quda-install/include/targets/generic" -DCMAKE_C_FLAGS="-O3 -fopenmp" \
  -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
  -DQUDA_DIR="$top/quda-install" -DGPUTOOLKIT_DIR="${EBROOTCUDA:-/usr/local/cuda}" \
  -DHOSTCBLAS=OPENBLAS -DCBLAS_INC="$top/openblas/include" -DCBLAS_LIB="$top/openblas/lib/libopenblas.so"
run cmake --build quda_laph-build -j "$jobs" > quda_laph-build.log 2>&1 || { tail -40 quda_laph-build.log; exit 1; }
if [[ -z ${QLAPH_DRYRUN:-} ]]; then
  export LD_LIBRARY_PATH="$top/quda-install/lib:$top/openblas/lib:${LD_LIBRARY_PATH:-}"
  ldd quda_laph-build/quda_laph 2>&1 | tee quda_laph.ldd || true
  # The GPU driver libraries may be absent on a CPU node; run.sbatch checks them where they are needed.
  if grep 'not found' quda_laph.ldd | grep -vE 'libcuda\.so|libnvidia-ml\.so'; then echo 'missing libraries'; exit 1; fi
  grep -E '^QUDA_(MAX_MULTI_RHS|MULTIGRID_MRHS_LIST|DIRAC_LAPLACE|MPI|GPU_ARCH|PRECISION|RECONSTRUCT|MULTIGRID_NVEC_LIST|LARGE_KERNEL_ARG)' quda-build/CMakeCache.txt
  # The run always uses the C++ converter (the path rehearsed end to end). It must compile here.
  g++ -O2 -std=c++17 -o quda_laph-build/basis_to_qlaph tools/basis_to_qlaph.cc
  # Extra, never fatal: compare it with the Python converter where this node's python3 has numpy.
  if python3 -c 'import numpy' 2>/dev/null; then
    bash tools/test_converter.sh python3 || echo "CONVERTER COMPARISON NOT PASSED with this python3 (the run does not use Python for this)"
  else echo "python3 has no numpy: converter comparison skipped"; fi
  sha256sum quda_laph-build/quda_laph quda-install/lib/libquda.so openblas/lib/libopenblas.so | tee build.sha256
fi
echo "BUILD PASS $(date -Is)"
