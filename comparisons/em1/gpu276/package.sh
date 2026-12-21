#!/bin/bash
# New bench, reusing the pinned engines, not the previous runner.
set -euo pipefail
export LC_ALL=C
out=$(realpath -m "${1:?output directory}")
mkdir -p "$out"
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
kit="$work/gpu276"
mkdir -p "$kit"/{base,bismuth,duet-src,replay-src}
rev=a6025adcb013e7e336016ea53e12cea1e58495c5
git -C "$(git rev-parse --show-toplevel)" archive "$rev" src gpu > "$work/src.tar"
tar xf "$work/src.tar" -C "$kit/bismuth"
printf 'Solver %s + GPU269 / GPU274 / GPU275 engines, GPU276 harness (unmerged)\n' "$rev" > "$kit/REVISION"
sha256sum "$work/src.tar" | awk '{print $1"  git-archive-src-gpu"}' >> "$kit/REVISION"
cp ../a100/{bench_openblas.cpp,bridge.rs,common.hpp,gauge.hpp,poly.hpp} ../gpu275/base/rival.hpp fields.rs options.inc quda-select.inc "$kit/base/"
sed 's|^export QUDA_BUILD=.*|export QUDA_BUILD=$PWD/quda-build|' ../a100/environment.sh > "$kit/base/environment.sh"
patch -s -d "$kit" -p0 --fuzz=0 < rival.patch
cp ../gpu269/{check_slice.hpp,fold.cuh,fold.py,gpu_engine.hpp,layout.cuh,link_slice.py,prepare.py,projection.cu,slice_build.sh,trace.cuh} "$kit/"
cp ../gpu274/{cycle.cuh,duet.cuh,engine.sh} "$kit/duet-src/"
cp ../gpu275/replay-src/*.{cuh,cpp,inc,py,sh} "$kit/replay-src/"
cp ../gpu275/{basis.rs,device.cu,compare.cpp} QUDA_REVISION ../../{BASELINES.md,upstream.py,paired.py} "$kit/"
cp README.md build.sh collect.sh experiment.py gpu.sbatch inputs*.sha256 prep.sbatch replay.sh roster.py slice.cpp status.sh submit.sh tests.py trials.py validate.py "$kit/"
sed 's/gpu273/gpu276/g;s/DECISION|COMPLETE|SLICE_SECONDS/SCREEN_ONLY|COMPLETE|SECONDS|PAIRED/' ../gpu273/windows.txt.in > "$work/launcher"
cd "$kit"
for f in *.sh *.sbatch */*.sh; do bash -n "$f"; done
python3 -B tests.py
find . -type f -exec chmod 644 {} +
find . -type d -exec chmod 755 {} +
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
cd ..
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -czf "$out/pleiades-gpu276.tar.gz" gpu276
cd "$out"
sha256sum pleiades-gpu276.tar.gz | tee pleiades-gpu276.tar.gz.sha256
read -r hash _ < pleiades-gpu276.tar.gz.sha256
sed "s/@SHA@/$hash/g;s/@ID@/${hash:0:16}/g" "$work/launcher" > gpu276-windows.txt
