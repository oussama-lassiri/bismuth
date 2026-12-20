#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
files=(SHA256SUMS submitted upstream.txt build.sha256 provenance)
for phase in prep {light,charm}-{0,1,2}; do
    log="$phase-$(cat "submitted/$phase").log"
    marker="PASS $phase"
    if test "$phase" = prep; then marker="PREP PASS"; fi
    grep -Fxq "$marker" "$log" || { echo "Not complete: $phase"; exit 1; }
    files+=("$log")
    if test "$phase" != prep; then
        files+=("a100-$phase" "$phase.sha256" "$phase.ldd" "$phase.libs" "$phase-start.txt" "$phase-end.txt")
    fi
done
bash replay.sh
tmp=$(mktemp ./evidence.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
tar --exclude='*.table' -czf "$tmp" -T <(cut -c67- SHA256SUMS) "${files[@]}"
mv "$tmp" evidence.tar.gz
sha256sum evidence.tar.gz
