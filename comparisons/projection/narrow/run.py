"""Fresh processes, paired orders. Run with a new output directory."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

root = Path(sys.argv[1]).resolve()
folder = root / sys.argv[2]
folder.mkdir()
assert np.finfo(np.longdouble).nmant > 52
repeat = sys.argv[3:] == ['--repeat']
engines = ['mkl','proof','blis','candidate','interim','ob'] if repeat else ['candidate','ob','proof','mkl','interim','blis']


def run(seed, m, k, widths, log):
    rng = np.random.default_rng(seed)
    if m == 200 and k == 41472:
        a = np.empty((m,k),dtype='<c16')
        phase = rng.uniform(-np.pi, np.pi, k)
        for row, freq in zip(a, rng.choice(k, m, replace=False)):
            row[:] = np.exp(1j*(phase + (2*np.pi/k)*(freq*np.arange(k) % k)))/np.sqrt(k)
    else:
        a = (rng.normal(size=(m,k)) + 1j*rng.normal(size=(m,k))).astype('<c16')
    b = (rng.normal(size=(64,k)) + 1j*rng.normal(size=(64,k))).astype('<c16')
    want = np.einsum('mk,nk->nm', a.conj().astype(np.clongdouble), b[:max(widths)].astype(np.clongdouble))
    source = folder / f'input-{seed}'
    with source.open('xb') as f:
        a.tofile(f)
        b.tofile(f)
    for n in widths:
        for threads in (1,4):
            env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                       OMP_NUM_THREADS=str(threads), MKL_THREADING_LAYER='GNU', MKL_DYNAMIC='FALSE',
                       MKL_INTERFACE_LAYER='LP64', BLIS_NUM_THREADS=str(threads))
            hashes = {}
            for rnd in range(4):
                order = np.roll(engines,rnd//2)[::(-1)**rnd]
                for pos, engine in enumerate(order):
                    p = folder/f'{seed}-{n}-{threads}-{rnd}-{engine}'
                    args = ['taskset','-c',f'1-{threads}',root/engine/'bench_openblas',str(n),source,p,str(m),str(k)]
                    rows = subprocess.check_output(args,env=env,text=True).splitlines()
                    assert len(rows) == 4
                    got = np.fromfile(p,'<c16').reshape(n,m)
                    err = abs(got-want[:n])
                    rel = err/abs(want[:n])
                    assert np.isfinite(rel).all()
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                    _, ms, rss = zip(*(r.split(',') for r in rows))
                    print(seed,m,n,k,threads,rnd,pos,engine,*ms,*rss,err.max(),rel.max(),
                          sum((rel>1e-12).flat),digest,sep=',',file=log)
                    assert hashes.setdefault(engine,digest) == digest
                assert hashes['candidate'] == hashes['proof']


with (folder/'raw.csv').open('x', buffering=1) as log:
    print('seed,m,n,k,threads,pass,slot,engine,cold_ms,w1,w2,w3,cold_kib,k1,k2,k3,max_abs,max_rel,over_1e-12,sha256',file=log)
    widths = [64,4] if repeat else [4,64]
    run(624179,200,41472,widths,log)
    run(913057,200,41472,widths,log)
    if repeat:
        sys.exit(0)
    run(731967,137,12347,[1,2,3,4,5],log)
    run(240683,32,2049,[1,4],log)
