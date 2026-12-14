"""Sensitivity only. One measured column, 799 randomized, an artificial reverse perturbation."""
from pathlib import Path
import numpy as np
from reference import reference
import shutil
import tempfile
rng=np.random.default_rng(8152461)
h,n=400,800
root=Path('operators/s3_nev200')
col=np.fromfile('repeat/24.4.0.original','<c16')
assert col.size==800 and np.isfinite(col).all()
def noise():
    z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    return z/np.linalg.norm(z)
a=noise()*np.sqrt(n)*np.linalg.norm(col)
a[0]=col
g=np.repeat([1.,-1.],h)
r=(a.conj().T*g)*g[:,None]
err=noise()*np.linalg.norm(r)
for tag,mult in [('paired',0.),('perturbed',1e-8)]:
    folder=Path(tag)/'s3_nev200'
    folder.mkdir(parents=True)
    for t in (16,24):
        for suffix in ('h','diag'):
            p=root/f'ops_t{t}_{suffix}.bin'
            shutil.copyfile(p,folder/p.name)
    a.tofile(folder/'F_single.bin')
    b=r+mult*err
    b.tofile(folder/'R_single.bin')
    print(tag,np.linalg.norm(b-r)/np.linalg.norm(r),flush=True)
for tag in ['perturbed','paired']:
    src=Path(tag)/'s3_nev200'
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'data'
        with p.open('wb') as out:
            for x in ('F','R'):
                np.fromfile(src/f'{x}_single.bin','<c16').tofile(out)
            for t in (24,16):
                m=np.fromfile(src/f'ops_t{t}_h.bin','<c16').reshape(14,h,h)
                if t==16:m=m.conj().transpose(0,2,1)
                np.roll(m,7,axis=0).tofile(out)
            for t in (24,16):
                w=np.fromfile(src/f'ops_t{t}_diag.bin','<f8').reshape(7,n)
                (np.roll(w,h,axis=1) if t==16 else w).tofile(out)
        with open(f'{tag}.ref','x') as out:
            for x in reference(p,n,range(441)):print(x.real,x.imag,sep=',',file=out)
