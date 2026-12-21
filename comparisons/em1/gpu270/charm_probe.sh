#!/bin/bash
set -euo pipefail
# Additional one-batch exploration on Xc, not a held-out result or a selection rule.
for v in shift:6 base:6 shift:8; do
    bash local_visit.sh "${v%:*}" 24 0x526605 "${v#*:}" Xc 11 0.15
done
