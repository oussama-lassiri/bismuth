"""Independent real integer oracle for a dense cancellation stress case."""
from pathlib import Path
import numpy as np
from hashlib import sha256
import os,sys
os.chdir(Path(__file__).parent)
for size in sys.argv[1:]:
    n=int(size)
    h=n//2
    cell=f'hold{n}'
    assert n%4==0 and 2*n*n*(h*4)**2<2**53
    d=Path(cell)/('s3_nev'+str(n//4))
    d.mkdir(parents=True)
    rng=np.random.default_rng(216400313+n)
    def integers(shape):
        return rng.integers(-2,3,shape).astype('<f8')
    # One common phase per propagator. Every complex trace is real.
    # Bound on every real dot is n*n*(4*h)**2. No rounding in the oracle.
    def project(source):
        tag='t16' if source else 't24'
        m=integers((n,n))
        (m.T*(1-1j if source else 1+1j)).tofile(d/('R_single.bin' if source else 'F_single.bin'))
        diag=integers((7,n))
        diag.tofile(d/f'ops_{tag}_diag.bin')
        if source: diag=np.roll(diag,h,axis=1)
        b=integers((14,h,h))
        b.transpose(0,2,1).astype('<c16').tofile(d/f'ops_{tag}_h.bin')
        if source: b=b.transpose(0,2,1)
        bank=np.empty((21,n*n))
        def put(i,x):
            bank[i]=(x.T if source else x).ravel()
        for i,a in enumerate(diag):put(i,a[:,None]*m)
        for i,a in enumerate(b):
            top,bottom=a@m[:h],a@m[h:]
            put(7+i,np.vstack((bottom,-top) if i<7 else (top,bottom)))
        return bank
    u=project(False)
    v=project(True)
    ref=(-2*(v@u.T)).astype('<c16')
    assert np.isfinite(ref).all() and (ref.real==np.rint(ref.real)).all()
    np.save('refs/'+cell+'.npy',ref.ravel())
    print(cell,441*((n*n+767)//768)*40,np.count_nonzero(ref==0),sha256(ref.tobytes()).hexdigest(),flush=True)
    del u,v
