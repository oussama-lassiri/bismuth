#!/bin/bash
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
bash ../gpu269/package.sh "$tmp"
echo "635d1feff4eb093349a09feaaa456f7750f4ba14975bc08b21eba1d2f8e13272  $tmp/pleiades-gpu269.tar.gz" | sha256sum --quiet -c
tar xzf "$tmp/pleiades-gpu269.tar.gz" -C "$tmp"
mv "$tmp/gpu269" "$tmp/gpu270"
cp regression.py challenge.py shift.py stream.py make_variant.sh README.md "$tmp/gpu270/"
python3 assemble.py "$tmp/gpu270"
cd "$tmp/gpu270"
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd ..
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -czf "$out/pleiades-gpu270.tar.gz" gpu270
cd "$out"
sha256sum pleiades-gpu270.tar.gz | tee pleiades-gpu270.tar.gz.sha256
