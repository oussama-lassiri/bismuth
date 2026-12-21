#!/bin/bash
# Run on the workstation (has all sources): creates OUTDIR/qlaph-cluster.tar.gz, a self-contained
# kit (no internet needed on PLEIADES): pinned QUDA/CCCL/quda_laph sources as git archives, Eigen
# and CPM as downloaded by the established rival kit, OpenBLAS 0.3.28 release tarball, the
# quda_laph patches, the Python tools and these SLURM scripts.
# Usage: bash cluster/package.sh OUTDIR
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=$(realpath -m "${1:?usage: package.sh OUTDIR}")
mkdir -p "$out"
stage=$(mktemp -d "$out/stage.XXXX")
trap 'rm -rf "$stage"' EXIT
k=$stage/qlaph-cluster
mkdir -p "$k/src"
git -C "$here/src/quda" archive --prefix=quda/ c1224c5881a3cd947952de7ebf817319b9a6af61 | gzip -n > "$k/src/quda-c1224c5.tar.gz"
git -C "$here/src/cccl" archive --prefix=cccl/ 263dd82a0cb1aa77e1c7b54b53c921a2bba81d0f | gzip -n > "$k/src/cccl-263dd82.tar.gz"
git -C "$here/src/quda_laph" archive --prefix=quda_laph/ e74c74b776126237c37c7fe70879b0552ea61114 | gzip -n > "$k/src/quda_laph-e74c74b.tar.gz"
cp "$here/src/eigen.tar.bz2" "$here/src/cpm/CPM_0.40.2.cmake" "$here/src/dl/OpenBLAS-0.3.28.tar.gz" "$k/src/"
cp -r "$here/patches" "$here/patches-optional" "$k/"
mkdir -p "$k/tools"
cp "$here"/tools/{qlaph_iomap,basis_to_qlaph,make_input,read_peramb,parse_logs,stamp}.py "$k/tools/"
cp "$here"/tools/basis_to_qlaph.cc "$here"/tools/test_converter.sh "$k/tools/"
cp "$here"/cluster/{build.sbatch,run.sbatch,libpath.sh,submit.sh,roster.txt,README.txt} "$here/QLAPH.md" "$k/"
(cd "$k" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$stage" -czf "$out/qlaph-cluster.tar.gz" qlaph-cluster
(cd "$out" && sha256sum qlaph-cluster.tar.gz | tee qlaph-cluster.tar.gz.sha256)
du -h "$out/qlaph-cluster.tar.gz"
