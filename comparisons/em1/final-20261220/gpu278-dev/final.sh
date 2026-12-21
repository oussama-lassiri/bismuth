#!/bin/bash
# final.sh : hash the real input files, package, then run the full-size input step from the package itself.
set -euo pipefail
cd "$(dirname "$0")"
export REPO=$HOME/bismuth
{
  (cd work/f24b && sha256sum 0x526601 0x527641 0x527642)
  (cd ../../gpu276/inputs-rehearsal && sha256sum basis24)
  (cd fields && sha256sum em1-t30 em1-t48 em1-t58)
  (cd basis && for k in 30 48 58; do sha256sum em1-t$k | sed 's|  |  laph-|'; done)
} > gpu278/inputs24.sha256
cat gpu278/inputs24.sha256
out=$PWD/release
test ! -e "$out"
bash ../qlaph/cluster/package.sh "$PWD/work/qpkg" | sed -n 1p
bash gpu278/package.sh "$out" "$PWD/fields" work/qpkg/qlaph-cluster.tar.gz
