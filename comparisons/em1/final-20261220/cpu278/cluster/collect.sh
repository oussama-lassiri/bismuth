#!/bin/bash
# Pack the logs of all finished jobs. "partial" also packs unfinished ones.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
ids=$(cat submitted/* | paste -sd,)
left=$(squeue -h -j "$ids" 2> /dev/null | wc -l)
if test "$left" -gt 0 && test "${1:-}" != partial; then
    echo "$left jobs are still waiting or running. Check Status, or use Partial to collect what is finished."
    exit 1
fi
bash status.sh > status.txt 2>&1 || true
cat status.txt
files=(SHA256SUMS submitted status.txt *-[0-9]*.log)
while IFS= read -r f; do files+=("$f"); done < <(find runs -type f \( -name '*.log' -o -name '*.in' -o -name 'global.h' \) 2> /dev/null)
tar -czf evidence.tmp "${files[@]}"
mv evidence.tmp evidence.tar.gz
sha256sum evidence.tar.gz
