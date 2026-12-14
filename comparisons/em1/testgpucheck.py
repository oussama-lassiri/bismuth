"""Parser and layout unit tests only. No scientific input or GPU timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gpucheck import audit,matrices
def fail(f):
    try:f()
    except ValueError:return
    raise AssertionError('accepted invalid input')
def row(s,j,n):
    return ''.join(f'RHS local={k} rel=1e-11\n' for k in range(n))+f'BATCH source={s} base={j} width={n} rc=0 max=1e-11 matvecs=52 restarts=3\n'
for sources in [(16,), (16,24)]:
    log=''.join(row(t,j,16) for t in sources for j in range(0,800,16))
    assert len(audit(log,sources)[0])==len(sources)*800
    for bad in (log[:-120],log+log,log.replace('rel=1e-11','rel=nan',1),log.replace('rel=1e-11','rel=1.0001e-10',1),
                log.replace('rc=0','rc=1',1),log.replace('base=0','base=1',1),log.replace('local=5','local=4',1),
                log.replace('max=1e-11','max=2e-11',1),log.replace('matvecs=52','matvecs=-1',1)):
        fail(lambda:audit(bad,sources))
assert len(audit(row(16,0,16)+row(16,16,5),(16,),21)[0])==21
with TemporaryDirectory() as d:
    a,b=Path(d)/'a',Path(d)/'b'
    x=np.arange(128,dtype='<c16')
    x.tofile(a);x.tofile(b)
    matrices(a,b,8,2)
    for y in [x[:-1],x.copy(),x+1]:
        if y.shape==x.shape and np.array_equal(y,x):
            y[0]=complex(-0.,0.)
        y.tofile(b)
        fail(lambda:matrices(a,b,8,2))
    x[-1]=np.nan
    x.tofile(a);x.tofile(b)
    fail(lambda:matrices(a,b,8,2))
print('GPU audit parser and binary comparison tests passed')
