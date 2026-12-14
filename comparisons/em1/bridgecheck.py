"""One-entry artificial tau matrices exercise the handoff. No physics timing."""
import numpy as np
from pathlib import Path
import subprocess,sys,csv
data=Path(sys.argv[1])
root=data/'s3_nev200'
tmp=Path('bridgecheck')
tmp.mkdir()
def ops(t,source):
    d=np.fromfile(root/f'ops_t{t}_diag.bin','<f8').reshape(7,800)
    h=np.fromfile(root/f'ops_t{t}_h.bin','<c16').reshape(14,400,400)
    a=h[7:,0,0]
    return np.r_[d[:,400 if source else 0],np.zeros(7),a.conj() if source else a].astype(np.clongdouble)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['case','engine','entries','max_abs','max_relative','structural_zeros'])
for kind,count in [('single',1),('batch6',6)]:
    want=[]
    for j in range(count):
        t=24 if count==1 else 19+j
        suffix='single' if count==1 else f'b{j}'
        f=np.clongdouble(complex(1+t/16,16/256))
        r=np.clongdouble(complex(1+16/16,24/256)) if count==1 else f.conj()
        for name,value in [('F',f),('R',r)]:
            x=np.fromfile(root/f'{name}_{suffix}.bin','<c16')
            assert x.size==640000 and x[0]==value and np.count_nonzero(x)==1
        want.extend((-np.outer(ops(16,True),ops(t,False))*f*r).ravel())
    want=np.array(want)
    old=None
    for engine in ('previous','candidate','mkl-outer','ob-outer'):
        tag=engine if '-' not in engine else 'previous'
        mode='bismuth' if '-' not in engine else engine
        dst=tmp/f'{kind}.{engine}.bin'
        with dst.with_suffix('.log').open('x') as log:
            subprocess.run(['taskset','-c','1-4',f'offline/build/{tag}/bench_openblas','tables','--engine',mode,'--kind',kind,'--data',data,
                            '--nev','200','--n','800','--reps','1','--capture',dst],stdout=log,stderr=subprocess.STDOUT,check=True)
        if engine=='previous':old=dst.read_bytes()
        if engine=='candidate':assert old==dst.read_bytes()
        got=np.fromfile(dst,'<c16')
        assert got.size==len(want) and np.isfinite(got).all()
        delta=abs(got-want)
        ratio=delta[want!=0]/abs(want[want!=0])
        assert (got[want==0]==0).all() and max(ratio)<=1e-12
        w.writerow([kind,engine,len(want),max(delta),max(ratio),sum(want==0)])
        sys.stdout.flush()
