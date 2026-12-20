#!/bin/bash
# Evidence ZIP, after extraction. No CUDA, Slurm, QUDA or NumPy required.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet -c SHA256SUMS
export PYTHONPATH=$PWD/evidence PYTHONDONTWRITEBYTECODE=1
(cd evidence && sha256sum --quiet -c before-ranking.sha256)
python3 src/audit.py evidence | tee >(cat >&2) | diff evidence/result.txt -
python3 src/check_window.py evidence/stream | tee >(cat >&2) | diff evidence/window.txt -
python3 src/columns.py evidence/stream
python3 src/negative.py evidence
grep -Fxq 'LIMITS PASS' evidence/limits.log
cd evidence/rehearsal
python3 challenge.py smoke replay
python3 slices.py light small replay
python3 regression.py
echo 'GPU273 evidence replay PASS'
