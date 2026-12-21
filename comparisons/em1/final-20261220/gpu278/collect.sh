#!/bin/bash
# Pack whatever has finished. Refuses only if a GPU job is still pending or running.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test -s submitted/prep || { echo 'Nothing submitted'; exit 1; }
ids=$(paste -sd, <(cat submitted/*))
left=$(squeue -h -j "$ids" 2> /dev/null | wc -l)
if test "$left" -gt 0 && test "${1:-}" != partial; then
    echo "$left jobs are still waiting or running. Check Status, or use Partial to collect what is finished."
    exit 1
fi
files=()
add() { for f in "$@"; do if test -e "$f"; then files+=("$f"); fi; done; }
add SHA256SUMS submitted upstream.txt build.sha256 inputs.sha256 provenance laph-*.log check-*.log prep-*.log breakdown-*
for case in em1 light charm; do
    for i in 0 1 2; do
        p=$case-$i
        add "$p"-[0-9]*.log "a100-$p" "$p.sha256" "$p.ldd" "$p.libs" "$p-start.txt" "$p-end.txt"
    done
done
# Optional QUDA-LapH arm beside this folder: text results only, whatever has finished.
if test -d ../qlaph-cluster; then
    rm -rf laph-results
    mkdir laph-results
    for f in ../qlaph-cluster/{build-*.log,run-*.log,build.sha256,runs-*/env.txt,runs-*/summary.csv,runs-*/logs/*.log}; do
        if test -f "$f"; then
            to=laph-results/${f#../qlaph-cluster/}
            mkdir -p "${to%/*}"
            cp "$f" "$to"
        fi
    done
    files+=(laph-results)
fi
bash replay.sh | tee replay.txt
for f in laph-results/runs-*/summary.csv; do if test -f "$f"; then sed 's/^/LAPH /' "$f"; fi; done
files+=(replay.txt)
tmp=$(mktemp ./evidence.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
tar --exclude='*.table' --exclude='cache' -czf "$tmp" -T <(cut -c67- SHA256SUMS) "${files[@]}"
mv "$tmp" evidence.tar.gz
trap - EXIT
sha256sum evidence.tar.gz
