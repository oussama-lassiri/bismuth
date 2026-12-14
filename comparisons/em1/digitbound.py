"""Diagnostic upper envelope for cancellation before the trace. Moderate inputs only."""
from pathlib import Path
import numpy as np
import sys,csv,math
from finalscore import load
def rows(root,t,source,n):
    h=n//2
    d=np.abs(np.fromfile(root/f'ops_t{t}_diag.bin','<f8').reshape(7,n))
    b=np.abs(np.fromfile(root/f'ops_t{t}_h.bin','<c16').reshape(14,h,h))
    return np.vstack([np.roll(d,h,axis=1) if source else d,np.tile(b.sum(axis=2 if source else 1),(1,2))])
def envelope(root,suffix,n,t):
    f=np.fromfile(root/f'F_{suffix}.bin','<c16').reshape(n,n)
    r=np.fromfile(root/f'R_{suffix}.bin','<c16').reshape(n,n)
    h = n//2
    a,b=rows(root,t,False,n),rows(root,16,True,n)
    # A and B have one nonzero block per block row. Keep the two
    # row halves separate so disjoint support contributes exactly zero.
    fmax=abs(f).reshape(2,h,2,h).max(axis=3)
    rmax=abs(r).reshape(2,h,2,h).max(axis=3)
    plain=np.outer(b@fmax.max(axis=2).ravel(),a@rmax.max(axis=2).ravel())
    sharp=np.zeros((21,21))
    flip=np.repeat([0,1,0],7)
    for i in [0,1]:
        for j in [0,1]:
            left=a[:,i*h:i*h+h]@rmax[i]
            right=b[:,j*h:j*h+h]@fmax[j]
            sharp+=right[:,i^flip]*left[:,j^flip].T
    assert (sharp<=plain*(1+1e-12)).all()
    return plain.ravel(),sharp.ravel()
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,table,before_bad,partial_flags,partial_misses,bound_flags,bound_misses,union_flags,union_misses,zero_flags,split_flags,split_misses,split_zero_flags,split_union_flags,split_union_misses'.split(','))
files=list(Path('alternate-results').glob('*.log'))+list(Path('new-alt').glob('*.log'))+[Path('inside/audit.log')]
for p in sorted(files):
    case='inside' if p.stem=='audit' else p.stem
    root,=Path(case).glob('s3_nev*')
    batch=(root/'F_b0.bin').exists()
    z=np.fromfile(p.with_suffix('.bin'),'<c16').reshape(-1,441)
    signals=np.array([float(x.split(',')[2]) for x in p.read_text().splitlines() if x.startswith('PROBE ')]).reshape(z.shape)
    for t,got in enumerate(z):
        suffix=f'b{t}' if batch else 'single'
        n=math.isqrt((root/f'F_{suffix}.bin').stat().st_size//16)
        m,split=envelope(root,suffix,n,19+t if batch else 24)
        assert np.isfinite(m).all()
        if case=='inside':
            u=np.repeat([1.,0.,1.],7)
            v=u.copy()
            v[14]=2.**-53
            exact=-np.outer(u,v).ravel()
        else:exact=load(case,t)
        bad=abs(got-exact)>np.longdouble('1e-12')*abs(exact)
        a=signals[t]>4096
        b=(abs(got)<=1e-11*m)&(m>0)
        c=(abs(got)<=1e-11*split)&(split>0)
        w.writerow([case,t,sum(bad),sum(a),sum(bad&~a),sum(b),sum(bad&~b),sum(a|b),sum(bad&~(a|b)),sum(b&(got==0)),sum(c),sum(bad&~c),sum(c&(got==0)),sum(a|c),sum(bad&~(a|c))])
