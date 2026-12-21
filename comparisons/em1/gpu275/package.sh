#!/bin/bash
# Package outside the tree, without including any local solver changes.
set -euo pipefail
export LC_ALL=C
umask 022
out=$(realpath -m "${1:?output directory}")
mkdir -p "$out"
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
kit="$work/gpu275"
mkdir -p "$kit"/{base,bismuth,duet-src,replay-src}
rev=a6025adcb013e7e336016ea53e12cea1e58495c5
git -C "$(git rev-parse --show-toplevel)" archive "$rev" src gpu > "$work/src.tar"
tar xf "$work/src.tar" -C "$kit/bismuth"
printf 'Solver %s + GPU275 replay over GPU269/274 (unmerged)\n' "$rev" > "$kit/REVISION"
sha256sum "$work/src.tar" | awk '{print $1"  git-archive-src-gpu"}' >> "$kit/REVISION"
cp ../a100/{bench_openblas.cpp,bridge.rs,common.hpp,environment.sh,gauge.hpp,poly.hpp} base/{fields.rs,quda-select.inc,rival.hpp} "$kit/base/"
cp ../gpu269/{check_slice.hpp,fold.cuh,fold.py,gpu_engine.hpp,layout.cuh,link_slice.py,prep.sbatch,prepare.py,projection.cu,slice_build.sh,trace.cuh} "$kit/"
cp ../gpu274/{cycle.cuh,duet.cuh,engine.sh} "$kit/duet-src/"
cp replay-src/*.{cuh,cpp,inc,py,sh} "$kit/replay-src/"
cp ../../{BASELINES.md,upstream.py,paired.py} QUDA_REVISION "$kit/"
cp README.md basis.rs build.sh check.py collect.sh compare.cpp device.cu gpu.sbatch guard_tests.py local.sha256 original.sha256 replay.sh slice.cpp slices.py status.sh submit.sh trials.py "$kit/"
cp ../gpu273/windows.txt.in "$work/"
cd "$kit"
for f in *.sh *.sbatch */*.sh; do bash -n "$f"; done
python3 -B -c 'from pathlib import Path; [compile(p.read_text(),str(p),"exec") for p in Path(".").rglob("*.py")]'
find . -type f -exec chmod 644 {} +
find . -type d -exec chmod 755 {} +
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
cd ..
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -czf "$out/pleiades-gpu275.tar.gz" gpu275
cd "$out"
sha256sum pleiades-gpu275.tar.gz | tee pleiades-gpu275.tar.gz.sha256
read -r hash _ < pleiades-gpu275.tar.gz.sha256
{
    echo '# GPU275 is synthetic and has one QUDA control per mass. Not a production or best-rival test.'
    echo '# No default submission. Only for explicit diagnostic reproduction: ScreenOnly, Status or Collect.'
    echo "\$action = 'Hold'"
    echo "if (\$action -notin 'ScreenOnly','Status','Collect') { throw 'GPU275 on hold. No jobs submitted.' }"
    sed "1,3d;s/@SHA@/$hash/g;s/@ID@/${hash:0:16}/g;s/gpu273/gpu275/g;s/Submit/ScreenOnly/g;s/bash submit.sh;/bash submit.sh --screen-only;/;s/DECISION|COMPLETE|SLICE_SECONDS/SCREEN_ONLY|COMPLETE/" "$work/windows.txt.in"
} > gpu275-windows.txt
