#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
variant=$1
case "$variant" in shift|stream|both) ;; *) exit 2 ;; esac
dir=bin/$variant
mkdir -p "$dir"
python3 - "$variant" <<'PY'
from pathlib import Path
import sys
which=sys.argv[1]
src=Path('bin/clean.inc').read_text()
if which in ('shift','both'):
    import shift
    src=shift.install(src)
if which in ('stream','both'):
    import stream
    src=stream.install(src)
Path('bin',which,'clean.inc').write_text(src)
PY
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -I"$dir" device.cu -lcublas -o "$dir/lib269_clean.so"
