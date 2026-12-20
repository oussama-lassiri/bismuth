#!/bin/bash
# package.sh OUTPUT [FIELD_DIR LAPH_ARCHIVE]: the code archive, the field archive and the Windows launcher.
set -euo pipefail
export LC_ALL=C
out=$(realpath -m "${1:?output directory}")
fields=${2:+$(realpath "$2")}
laph=${3:+$(realpath "$3")}
repo=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
mkdir -p "$out"
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
kit=$work/gpu278
rev=a6025adcb013e7e336016ea53e12cea1e58495c5
mkdir -p "$kit/bismuth"
git -C "$repo" archive "$rev" src gpu > "$work/src.tar"
tar xf "$work/src.tar" -C "$kit/bismuth"
printf 'Solver %s + GPU276 engine (DUET1) + GPU278 engine (DUET2), unmerged\n' "$rev" > "$kit/REVISION"
sha256sum "$work/src.tar" | awk '{print $1"  git-archive-src-gpu"}' >> "$kit/REVISION"
tar c --exclude=__pycache__ --exclude=package.sh --exclude=windows.txt.in . | tar x -C "$kit"
cp windows.txt.in "$work/launcher"
cd "$kit"
for f in *.sh *.sbatch */*.sh; do bash -n "$f"; done
python3 -B tests.py
find . -type f -exec chmod 644 {} +
find . -type d -exec chmod 755 {} +
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
pack() { tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner "$@"; }
cd ..
pack -czf "$out/pleiades-gpu278.tar.gz" gpu278
test -n "$fields" || { echo 'Code archive only'; sha256sum "$out/pleiades-gpu278.tar.gz"; exit; }
# Gauge fields travel separately: they are large and do not change when the code does.
mkdir "$work/f"
for f in em1-t30 em1-t48 em1-t58; do ln "$(realpath "$fields/$f")" "$work/f/$f" 2> /dev/null || cp "$(realpath "$fields/$f")" "$work/f/$f"; done
(cd "$work/f" && grep -E ' em1-t(30|48|58)$' "$kit/inputs24.sha256" | sha256sum --quiet -c -)
pack --mode=644 -cf "$out/gpu278-fields.tar" -C "$work/f" em1-t30 em1-t48 em1-t58
cd "$out"
cp "$laph" qlaph-cluster.tar.gz
sha256sum pleiades-gpu278.tar.gz gpu278-fields.tar qlaph-cluster.tar.gz | tee gpu278.sha256
code=$(sed -n 1p gpu278.sha256 | cut -c1-64)
data=$(sed -n 2p gpu278.sha256 | cut -c1-64)
sed "s/@SHA@/$code/g;s/@ID@/${code:0:16}/g;s/@FIELDS@/$data/g;s/@LAPH@/$(sed -n 3p gpu278.sha256 | cut -c1-64)/g" "$work/launcher" > gpu278-windows.txt
