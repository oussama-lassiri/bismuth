"""Extended reference for uniform dyadic inputs only. No timing."""
from pathlib import Path
import sys
import tempfile
import numpy as np
from input import write
from reference import reference


def digits(a):
    # Uniform samples in [-1,1) from input.py are exact multiples of 2**-52.
    assert (abs(a.real)<=1).all() and (abs(a.imag)<=1).all()
    x = a.astype(np.complex128)
    assert (x==a).all()
    parts = []
    for _ in range(3):
        x *= 2**18
        y = np.trunc(x.real)+1j*np.trunc(x.imag)
        parts.append(y)
        x -= y
    assert not x.any()
    return parts


def multiply(a,b):
    # Each real component in a digit product is bounded by 2*k*2**36,
    # including partial sums. Accumulate equal powers before scaling.
    assert a.shape[1] <= 1024
    x,y = digits(a),digits(b)
    value = np.zeros((a.shape[0],b.shape[1]),np.clongdouble)
    for degree in reversed(range(5)):
        layer = sum(x[i] @ y[degree-i] for i in range(3) if 0<=degree-i<3)
        value *= 2.**-18
        value += layer
    return value * 2.**-36


folder = Path(sys.argv[1])
case,n,seed,_ = folder.name.split('-')
assert case=='random'
n = int(n)
with tempfile.TemporaryDirectory() as d:
    path = Path(d)/'input'
    write(path,n,int(seed),case)
    want = reference(path,n,range(441),multiply)
    assert np.isfinite(want).all() and (abs(want)>0).all()
    if n<=160:
        other = reference(path,n,range(441))
        assert np.all(abs(want-other)<1e-14*abs(other))
    print('seed,table,engine,checked,max_abs,max_rel,worst,over_1e-12,failed_indices')
    for p in sorted(folder.glob('*.0')):
        got = np.fromfile(p,'<c16')
        assert len(got)==441 and np.isfinite(got).all()
        err = abs(got-want)
        rel = err/abs(want)
        bad = np.flatnonzero(rel>1e-12)
        print(seed,0,p.stem,441,max(err),max(rel),np.argmax(rel),len(bad),
              '+'.join(map(str,bad)) or '-',sep=',')
