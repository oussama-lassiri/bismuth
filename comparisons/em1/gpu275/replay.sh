#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
for mass in light charm; do
    sha256sum --quiet -c "slice-$mass.sha256"
    python3 -B check.py 24 replay "$mass"
    python3 -B guard_tests.py "$mass"
done
