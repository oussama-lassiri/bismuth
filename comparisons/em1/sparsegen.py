"""Generated sparse cancellation controls only. Never label these Em1."""
from pathlib import Path
import numpy as np
from hashlib import sha256
import os,sys
import check_tables as checker
os.chdir(Path(__file__).parent)
for spec in sys.argv[1:]:
    n,u,v,links=map(int,spec.split(','))
    assert n%4==0 and 1<=u<=7 and 1<=v<=7 and 0<=links<=7
    cell=f'hold{n}'
    d=Path(cell)/('s3_nev'+str(n//4))
    d.mkdir(parents=True)
    rng=np.random.default_rng(411223011+n)
    def z(shape): return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(n)
    # Files store column-major matrices. For each of the first u pairs
    # of sink rows force identical forward entries and identical reverse
    # columns over the support of the first v source diagonals.
    f,r=z((n,n)),z((n,n))
    h=n//2
    for i in range(u):
        f[:h,2*i+1]=f[:h,2*i]
        r[2*i+1,:h]=r[2*i,:h]
    f.tofile(d/'F_single.bin')
    r.tofile(d/'R_single.bin')
    for tag in ('t16','t24'):
        diag=rng.uniform(-1,1,(7,n))
        if tag=='t16': diag[:v,:h]=0. # Source half-swap on read.
        else:
            diag[:u]=0.
            for i in range(u):diag[i,2*i:2*i+2]=[1.,-1.]
        diag.tofile(d/f'ops_{tag}_diag.bin')
        b=z((14,h,h))
        for i in range(links):b[i]=(-1)**i*1j*b[13-i]
        b.tofile(d/f'ops_{tag}_h.bin')
    ref=checker.reference(d,n,'single',0)
    assert np.isfinite(ref).all() and np.count_nonzero(ref.reshape(21,21)[:v,:u])==0
    np.save('refs/'+cell+'.npy',ref.reshape(-1))
    print(cell,u,v,links,np.count_nonzero(ref==0),sha256(ref.astype('<c16').tobytes()).hexdigest(),flush=True)
