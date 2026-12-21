#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
shopt -s nullglob
for phase in prep profile rank slice-charm slice-light; do
    file="$phase-$(cat "submitted/$phase").log"
    match="PASS $phase"
    if test "$phase" = prep; then match='PREP PASS'; fi
    grep -Fxq "$match" "$file" || { echo "No pass for $phase yet. Run bash status.sh."; exit 1; }
    if test "$phase" != prep; then sha256sum --quiet -c "$phase.sha256"; fi
done
bash replay.sh
files=(REVISION replay.sh submitted *.py *.log *.txt *.ldd *.sha256 SHA256SUMS smoke smoke-charm smoke-light profile rank slice-charm slice-light)
tmp=$(mktemp ./evidence.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
tar --exclude='*.table' -czf "$tmp" "${files[@]}"
mv "$tmp" evidence.tar.gz
sha256sum evidence.tar.gz
