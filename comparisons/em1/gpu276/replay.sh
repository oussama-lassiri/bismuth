#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python3 -B tests.py
python3 -B - <<'PY'
import json
from upstream import GIT
from trials import sha
from pathlib import Path
lines = Path("upstream.txt").read_text().splitlines()
if len(lines) != 2 or not lines[0].startswith("GPU276 synthetic, not group production "):
    raise ValueError("missing upstream check")
receipt = json.loads(lines[1])
if (receipt["project"] != "quda" or receipt["pin"] != Path("QUDA_REVISION").read_text().strip()
        or (receipt["url"], receipt["track"]) != GIT["quda"]):
    raise ValueError("wrong QUDA pin or track")
for name in ("CMakeCache.txt","flags.make","link.txt"):
    path = Path("provenance") / name
    if f"{sha(path)}  {path}" not in Path("build.sha256").read_text().splitlines():
        raise ValueError(f"unverified {path}")
PY
for mass in light charm; do
    for idx in 0 1 2; do
        sha256sum --quiet -c "$mass-$idx.sha256"
    done
    python3 -B experiment.py replay "$mass" report
done
