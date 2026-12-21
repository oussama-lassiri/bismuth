#!/bin/bash
# LapH bases (48 slices, 200 vectors) for the Em1-like configurations; CPUs 16-23 only
set -euo pipefail
cd "$(dirname "$0")"
for f in em1-t36 em1-t30 em1-t38; do
  taskset -c 16-23 nice -n 10 ../laph/bin/laph fields/$f 24 200 basis/$f 8 > logs/laph-$f.log 2>&1
  echo "done $f $(date +%T)"
done
