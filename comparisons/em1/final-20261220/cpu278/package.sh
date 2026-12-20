#!/bin/bash
# Build release/ from src, kit and cluster. Leaves the field and vectors as they are.
set -euo pipefail
umask 022
cd "$(dirname "$0")"
tmp=$(mktemp -d build/pkg.XXXX)
d=$tmp/cpu278
mkdir -p "$d/kit"
cp -r src "$d/src"
cp kit/{bench_openblas.rs,sources.rs,build.sh,compare.py,paired.py,rival.py,runs.py,template.in} "$d/kit/"
cp cluster/* "$d/"
chmod 755 "$d"/*.sh "$d"/kit/*.sh
echo "bismuth a6025ad plus src/dirac/duet; files that differ:" > "$d/REVISION"
{
    base=$(mktemp -d build/base.XXXX)
    git -C ~/bismuth archive a6025ad src | tar x -C "$base"
    diff -rq "$base/src" src | sed "s#$base/src#old#" | sort
    rm -r "$base"
} >> "$d/REVISION" || true
(cd "$d" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
mkdir -p release
tar --sort=name --owner=0 --group=0 --mtime='2026-12-19' -C "$tmp" -czf release/pleiades-cpu278.tar.gz cpu278
tar --owner=0 --group=0 --mtime='2026-12-19' -C release -cf release/cpu278-field.tar.tmp em1-vectors -C "$PWD/release/field" em1-t38
mv release/cpu278-field.tar.tmp release/cpu278-field.tar
a=$(sha256sum < release/pleiades-cpu278.tar.gz | cut -c1-64) b=$(sha256sum < release/cpu278-field.tar | cut -c1-64)
login=$(grep -oE "[a-z0-9]+@fugg2[a-z.-]+" ../gpu277/race/pilot278/windows.txt.in | head -1)
sed "s/@SHA@/$a/g; s/@FIELD@/$b/g; s/@ID@/${a:0:16}/g; s/@LOGIN@/$login/" windows.txt.in > release/cpu278-windows.txt
(cd release && sha256sum pleiades-cpu278.tar.gz cpu278-field.tar cpu278-windows.txt > cpu278.sha256)
cat "$d/REVISION"
ls -la release
rm -r "$tmp"
