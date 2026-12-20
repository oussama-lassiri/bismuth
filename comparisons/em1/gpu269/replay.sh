#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for phase in profile rank slice-charm slice-light; do sha256sum --quiet -c "$phase.sha256"; done
python3 -B checks.py
for phase in smoke profile rank; do python3 -B screen.py "$phase" replay; done
for mass in charm light; do
    python3 -B slices.py "$mass" small replay
    python3 -B slices.py "$mass" replay
done
