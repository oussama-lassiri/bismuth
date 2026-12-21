set -eu
mkdir -p bin/replay
# Reuse QUDA's Eigen includes, without inheriting benchmark compile flags.
python3 - <<'PY'
import os, shlex, subprocess
from pathlib import Path
src=Path(os.environ['QUDA_BUILD'])/'tests/CMakeFiles/invert_test.dir/flags.make'
flags=shlex.split(next(l.split('=',1)[1] for l in src.read_text().splitlines() if l.startswith('CXX_INCLUDES')))
subprocess.run([os.environ['CXX'],'-O2','-fPIC','-std=c++17',*flags,'-c','replay-src/roots.cpp','-o','bin/replay/roots.o'],check=True)
PY
