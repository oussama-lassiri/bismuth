"""Generate unseen asymmetry and profile cases and compute independent dense references."""
from pathlib import Path
import numpy as np
from reference import reference
from input import write
import tempfile
cases=[(260,1776109,'profile'),(332,601165,'near'),(516,170913,'profile'),(804,380491,'profile')]
for n,seed,kind in cases:
    h=n//2
    dst=Path(str(seed))/f's3_nev{n//4}'
    dst.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'data'
        write(path,n,seed,kind)
        with path.open('r+b') as f:
            a=np.fromfile(f,'<c16',n*n);b=np.fromfile(f,'<c16',n*n)
            if n==516:
                b+=np.random.default_rng(seed+1).normal(scale=1e-8,size=n*n)
                f.seek(n*n*16);b.tofile(f)
            a.tofile(dst/'F_single.bin');b.tofile(dst/'R_single.bin')
            m=np.fromfile(f,'<c16',28*h*h).reshape(2,14,h,h)
            w=np.fromfile(f,'<f8',14*n).reshape(2,7,n)
            assert not f.read(1)
        for side,t in enumerate((24,16)):
            block=np.roll(m[side],7,axis=0)
            (block.conj().transpose(0,2,1) if side else block).tofile(dst/f'ops_t{t}_h.bin')
            (np.roll(w[side],h,axis=1) if side else w[side]).tofile(dst/f'ops_t{t}_diag.bin')
        with open(f'{seed}.ref','x') as out:
            for x in reference(path,n,range(441)):print(x.real,x.imag,sep=',',file=out)
