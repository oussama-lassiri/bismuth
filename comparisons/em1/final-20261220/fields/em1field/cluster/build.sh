#!/bin/bash
# Build openQCD-2.4.3 qcd1 + ms3 for 64 MPI ranks (8x2x2x2, local 6x12x12x12)
# on one 64-core node.  Usage:  bash build.sh [WORKDIR]
# Needs openQCD-2.4.3.tar.gz in WORKDIR (copied from the em1field directory) or
# downloads it from the author's page; checks the sha256 either way.
set -euo pipefail
W=${1:-$PWD}
cd "$W"
if command -v module >/dev/null 2>&1; then
  module purge
  module load 2025 GCC/14.3.0 OpenMPI/5.0.8
fi
if [ ! -f openQCD-2.4.3.tar.gz ]; then
  curl -fsSL --retry 2 -o openQCD-2.4.3.tar.gz https://luscher.web.cern.ch/luscher/openQCD/openQCD-2.4.3.tar.gz
fi
echo "d7c84e41caea0282dd065bbc62626a0446fae65a1f3530ea1f1a5d75cdfe90de  openQCD-2.4.3.tar.gz" | sha256sum -c -
rm -rf openqcd64 && mkdir openqcd64 && tar -xzf openQCD-2.4.3.tar.gz -C openqcd64 --strip-components=1
cd openqcd64
NP0=${NP0:-8}; NP1=${NP1:-2}; NP2=${NP2:-2}; NP3=${NP3:-2}
L0=$((48/NP0)); L1=$((24/NP1)); L2=$((24/NP2)); L3=$((24/NP3))
sed -i -E "/^#define NPROC0 /s/ [0-9]+\$/ $NP0/; /^#define NPROC1 /s/ [0-9]+\$/ $NP1/;
           /^#define NPROC2 /s/ [0-9]+\$/ $NP2/; /^#define NPROC3 /s/ [0-9]+\$/ $NP3/;
           /^#define L0(_TRD)? /s/ [0-9]+\$/ $L0/; /^#define L1(_TRD)? /s/ [0-9]+\$/ $L1/;
           /^#define L2(_TRD)? /s/ [0-9]+\$/ $L2/; /^#define L3(_TRD)? /s/ [0-9]+\$/ $L3/" include/global.h
grep -E '^#define (NPROC[0-3]|L[0-3](_TRD)?) ' include/global.h
MPICC_DIR=$(dirname "$(dirname "$(command -v mpicc)")")
MPI_INC=$(mpicc --showme:incdirs 2>/dev/null | awk '{print $1}' || true)
[ -n "$MPI_INC" ] || MPI_INC=$MPICC_DIR/include
make -C main -j 16 GCC=gcc MPI_HOME="$MPICC_DIR" MPI_INCLUDE="$MPI_INC" qcd1 ms3 > ../openqcd64-build.log 2>&1 \
  || { tail -30 ../openqcd64-build.log; exit 1; }
sha256sum main/qcd1 main/ms3
echo "BUILD OK: $W/openqcd64/main/qcd1 ($((NP0*NP1*NP2*NP3)) ranks)"
