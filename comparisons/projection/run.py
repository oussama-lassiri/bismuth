"""Generate orthonormal Fourier columns with random row phases, and random spinors."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

root = Path(sys.argv[1]).resolve()
seed = int(sys.argv[2])
rng = np.random.default_rng(seed)
k = 3*24**3
m = 200
a = np.empty((m,k),dtype='<c16')
phase = rng.uniform(-np.pi, np.pi, k)
for row, freq in zip(a, rng.choice(k, m, replace=False)):
    row[:] = np.exp(1j*(phase + (2*np.pi/k)*(freq*np.arange(k) % k)))/np.sqrt(k)
b = (rng.normal(size=(64,k)) + 1j*rng.normal(size=(64,k))).astype('<c16')
assert np.finfo(np.longdouble).nmant > 52
want = np.einsum('mk,nk->nm', a.conj().astype(np.clongdouble), b.astype(np.clongdouble))
folder = root / str(seed)
folder.mkdir()
with (folder/'input').open('xb') as f:
    a.tofile(f)
    b.tofile(f)
with (folder/'raw.csv').open('x', buffering=1) as log:
    print('seed,n,threads,pass,slot,engine,iteration,ms,peak_kib,max_abs,max_rel,over_1e-12,sha256',file=log)
    for n in (64,4):
        for threads in (4,1):
            env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                       OMP_NUM_THREADS=str(threads), MKL_THREADING_LAYER='GNU', MKL_DYNAMIC='FALSE',
                       MKL_INTERFACE_LAYER='LP64')
            for rnd in range(4):
                order = np.roll(['proof','ob','base','mkl','interim'],rnd//2)[::(-1)**rnd]
                for pos, engine in enumerate(order):
                    p = folder/f'{n}-{threads}-{rnd}-{engine}'
                    args = ['taskset','-c',f'1-{threads}',root/engine/'bench_openblas',str(n),folder/'input',p]
                    rows = subprocess.check_output(args,env=env,text=True).splitlines()
                    got = np.fromfile(p,'<c16').reshape(n,m)
                    err = abs(got-want[:n])
                    rel = err/abs(want[:n])
                    assert np.isfinite(rel).all()
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                    for row in rows:
                        print(seed,n,threads,rnd,pos,engine,row,err.max(),rel.max(),
                              sum((rel>1e-12).flat),digest,sep=',',file=log)
