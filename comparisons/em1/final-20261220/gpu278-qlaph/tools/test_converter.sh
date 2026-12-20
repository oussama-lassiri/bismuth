#!/bin/bash
# Test of basis_to_qlaph.{py,cc}: random 4^3 x 6 basis with 5 vectors (first 3 converted).
#  1. element check: the quda_laph file, read back with qlaph_iomap.latt_field ([t][z][y][x][c]),
#     equals our basis at [t][k][x][y][z][c] for every site (python + numpy);
#  2. the C++ twin writes byte-identical files.
# Usage: tools/test_converter.sh [python3-with-numpy]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
PY=${1:-python3}
d=$(mktemp -d "${TMPDIR_TEST:-$here/..}/.b2qtest.XXXXXX"); trap 'rm -rf "$d"' EXIT
"$PY" - "$d/basis" <<'EOF'
import sys, numpy as np
rng = np.random.default_rng(7)
rng.standard_normal((6, 5, 4 ** 3, 3, 2)).astype('<f8').tofile(sys.argv[1])
EOF
"$PY" "$here/basis_to_qlaph.py" "$d/basis" 4 6 5 "$d/py" --nev 3 --stout-rho 0.0 --sigma 1.0
g++ -O2 -std=c++17 -o "$d/b2q" "$here/basis_to_qlaph.cc"
"$d/b2q" "$d/basis" 4 6 5 "$d/cc" --nev 3 --stout-rho 0.0 --sigma 1.0
for k in 0 1 2; do cmp "$d/py_level.$k" "$d/cc_level.$k"; done
echo "C++ output byte-identical to Python output"
"$PY" - "$d" "$here" <<'EOF'
import sys, numpy as np
sys.path.insert(0, sys.argv[2])
from qlaph_iomap import IOMapFile
d = sys.argv[1]
B = np.fromfile(d + '/basis', '<f8').reshape(6, 5, 4, 4, 4, 3, 2)
B = B[..., 0] + 1j * B[..., 1]
for k in range(3):
    f = IOMapFile(f'{d}/py_level.{k}')
    assert f.file_id.strip() == 'Laph--SmearedQuarkLevelFile' and f'<Level>{k}</Level>' in f.header
    ext, F = f.latt_field((k,))
    assert tuple(ext) == (4, 4, 4, 6), ext          # [t][z][y][x][c]
    for (t, x, y, z) in [(0, 0, 0, 0), (5, 3, 2, 1), (2, 1, 3, 0), (4, 0, 1, 3)]:
        assert np.array_equal(F[t, z, y, x], B[t, k, x, y, z]), (k, t, x, y, z)
    assert np.array_equal(F, np.transpose(B[:, k], (0, 3, 2, 1, 4)))
print('element check OK: file[t][z][y][x][c] == basis[t][k][x][y][z][c]')
EOF
echo "TEST PASS"
