#!/bin/bash
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
kit="$tmp/gpu269"
mkdir -p "$kit"/{base,bismuth}
rev=a6025adcb013e7e336016ea53e12cea1e58495c5
git -C "$(git rev-parse --show-toplevel)" archive "$rev" src gpu > "$tmp/src.tar"
tar xf "$tmp/src.tar" -C "$kit/bismuth"
printf 'Solver %s + GPU269 experimental overrides (see prepare.py and device.cu)\n' "$rev" > "$kit/REVISION"
sha256sum "$tmp/src.tar" | awk '{print $1"  git-archive-src-gpu"}' >> "$kit/REVISION"
cp ../a100/{bench_openblas.cpp,bridge.rs,common.hpp,environment.sh,fields.rs,gauge.hpp,link.py,poly.hpp,quda-select.inc,rival.hpp} "$kit/base/"
cp *.cu *.cuh *.cpp *.hpp *.py *.rs build.sh compile.sh slice_build.sh "$kit/"
cp *.sbatch submit.sh status.sh collect.sh replay.sh README.md "$kit/"
cd "$kit"
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd ..
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -czf "$out/pleiades-gpu269.tar.gz" gpu269
cd "$out"
sha256sum pleiades-gpu269.tar.gz | tee pleiades-gpu269.tar.gz.sha256
