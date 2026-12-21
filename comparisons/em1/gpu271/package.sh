#!/bin/bash
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
bash ../gpu270/package.sh "$tmp"
echo "92a989ce7b9f9bcebf8003f80086f0fb66bcb44d4918f278cf6401a5d94d80f7  $tmp/pleiades-gpu270.tar.gz" | sha256sum --quiet -c
tar xzf "$tmp/pleiades-gpu270.tar.gz" -C "$tmp"
mv "$tmp/gpu270" "$tmp/gpu271"
cp accelerate.py "$tmp/gpu271/"
cp compile.sh "$tmp/gpu271/compile271.sh"
python3 assemble.py "$tmp/gpu271"
cd "$tmp/gpu271"
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd ..
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -czf "$out/pleiades-gpu271.tar.gz" gpu271
cd "$out"
sha256sum pleiades-gpu271.tar.gz | tee pleiades-gpu271.tar.gz.sha256
