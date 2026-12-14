"""Audit every synthetic profile entry, including the shared-source batch."""
from pathlib import Path
import sys
import tempfile
from input import write
from reference import reference
import numpy as np


def materialize(path, seed, source):
    n = 800
    with tempfile.TemporaryDirectory() as tmp:
        write(path,n,seed,'profile')
        if source != seed:
            other = Path(tmp)/'source'
            write(other,n,source,'profile')
            # The batch shares the first source operators, never its propagators.
            block = n*n//4 * 16
            with path.open('r+b') as out, other.open('rb') as src:
                for start, count in [(2*n*n*16 + 14*block, 14*block),
                                     (2*n*n*16 + 28*block + 7*n*8, 7*n*8)]:
                    out.seek(start)
                    src.seek(start)
                    out.write(src.read(count))


def generate(folder, seed, source):
    n = 800
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'input'
        materialize(path,seed,source)
        vals = reference(path,n,range(441))
    with (folder/f'{seed}.ref').open('x') as out:
        for x in vals:
            print(x.real,x.imag,sep=',',file=out)


def check(folder, jobs):
    print('seed,table,engine,checked,max_abs,max_rel,worst,over_1e-12,failed_indices')
    for job in jobs:
        case,n,first,_ = job.name.split('-')
        assert case in ('profile','batch') and n == '800'
        count = 6 if case == 'batch' else 1
        for table in range(count):
            seed = int(first)+table
            re,im = np.loadtxt(folder/f'{seed}.ref',dtype=np.longdouble,delimiter=',').T
            want = re+1j*im
            assert len(want)==441 and np.isfinite(want).all() and (abs(want)>0).all()
            outputs = sorted(p for p in job.glob('*.0') if p.stem!='in')
            assert outputs
            for path in outputs:
                got = np.fromfile(path,'<c16').reshape(count,441)[table]
                assert np.isfinite(got).all()
                err = abs(got-want)
                rel = err/abs(want)
                bad = np.flatnonzero(rel>1e-12)
                print(seed,table,path.stem,441,max(err),max(rel),np.argmax(rel),len(bad),
                      '+'.join(map(str,bad)) or '-',sep=',')


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    if sys.argv[2] == 'check':
        check(folder, list(map(Path,sys.argv[3:])))
    else:
        for pair in sys.argv[2:]:
            generate(folder, *map(int,pair.split('/')))
