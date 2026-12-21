#!/bin/bash
# Offline local evidence directory only, not the cluster runner.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cp -r *.py *.log smoke smoke-light build.sha256 ritz.jsonl "$temp"
(
    cd "$temp"
    python3 -B analyze.py > analysis.txt
    python3 -B confirm.py > confirm.txt
    python3 -B challenge.py smoke replay > recovered.log
    python3 -B slices.py light small replay >> recovered.log
    python3 -B regression.py
)
cmp analysis.txt "$temp/analysis.txt"
cmp local.csv "$temp/local.csv"
cmp confirm.txt "$temp/confirm.txt"
echo 'Verified local logs, paired statistics, holdout and 800-column rehearsal.'
