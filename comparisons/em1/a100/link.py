"""Use the pinned invert_test build's own compiler, defines, includes and link line."""
from pathlib import Path
import shlex
import subprocess
import sys

kit = Path(__file__).resolve().parent
tests = Path(sys.argv[1]).resolve() / 'tests'
out = Path('bin').resolve()
base = tests / 'CMakeFiles/invert_test.dir'
flags = [part for row in (base/'flags.make').read_text().splitlines()
         if row.startswith('CXX_') for part in shlex.split(row.split(' =', 1)[1])]
link = shlex.split((base/'link.txt').read_text())
obj = 'CMakeFiles/invert_test.dir/invert_test.cpp.o'
if link.count(obj) != 1 or link[link.index('-o')+1] != 'invert_test':
    raise ValueError('unrecognized QUDA build')
link[link.index(obj)] = str(out/'paired.o')
link[link.index('-o')+1] = str(out/'paired_quda')
link = [s for s in link if not s.startswith('-Wl,--dependency-file=')]
for cmd in ([link[0], *flags, '-fopenmp', '-DUSE_QUDA', '-c', str(kit/'bench_openblas.cpp'),
             '-o', str(out/'paired.o')],
            [*link, str(out/'quda.a'), '-fopenmp', '-l:libcrypto.so.3', '-lpthread', '-ldl']):
    print(cmd,flush=True)
    subprocess.run(cmd,cwd=tests,check=True)
