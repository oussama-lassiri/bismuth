#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
shopt -s nullglob
for phase in prep slice-light slice-charm; do
    file="$phase-$(cat "submitted/$phase").log"
    match="PASS $phase"
    if test "$phase" = prep; then match='PREP PASS'; fi
    grep -Fxq "$match" "$file" || { echo "No pass for $phase yet. Run bash status.sh."; exit 1; }
done
bash replay.sh
files=(submitted *.log *.txt *.ldd build.sha256 slice-*.sha256 SHA256SUMS slice-light slice-charm)
tmp=$(mktemp ./evidence.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
tar --exclude='*.table' -czf "$tmp" -T <(cut -c67- SHA256SUMS) "${files[@]}"
mv "$tmp" evidence.tar.gz
sha256sum evidence.tar.gz
