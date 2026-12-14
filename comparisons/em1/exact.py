"""Dyadic oracle for the screened moderate-scale cells, with no projected rounding."""
from fractions import Fraction
from pathlib import Path
import numpy as np
import csv,sys,math
from finalscore import load
BITS=16
B=1<<BITS

def split(x):
    # Signed base-B digits, leading digit in units of one. Work only in a
    # limited range where the power-of-two shifts and subtractions are exact.
    assert np.isfinite(x).all() and abs(x).max()<B
    assert np.all((x==0)|(abs(x)>2.**-200))
    out=[]
    while True:
        t=np.trunc(x)
        out.append(t)
        x=(x-t)*B
        if not x.any(): return out
        assert len(out)<18

def product(a,b,diag=False):
    left,right=split(a),split(b)
    # Binary64 exact integers for all intermediate real products and
    # additions. Each component in one dot has at most 400 terms.
    inner=1 if diag else a.shape[1]
    assert 2*inner*min(len(left),len(right))*B**2 < 2**53
    y=np.zeros((len(left)+len(right)+1,)+b.shape,dtype=np.int64)
    def mul(x,z):
        return x[:,None]*z if diag else x@z
    for i,x in enumerate(left):
        if not x.any():continue
        for j,z in enumerate(right):
            if not z.any():continue
            val=y[i+j+2]
            # Real matrix products only. Inputs and all partial results are exact integers.
            ar,ai=x[...,0].copy(),x[...,1].copy()
            br,bi=z[...,0].copy(),z[...,1].copy()
            val[...,0]+=(mul(ar,br)-mul(ai,bi)).astype(np.int64)
            val[...,1]+=(mul(ar,bi)+mul(ai,br)).astype(np.int64)
    for k in range(len(y)-1,0,-1):
        q=y[k]>>BITS
        y[k]-=q*B
        y[k-1]+=q
    assert abs(y[0]).max()<B
    return y

def project(root,n,t,suffix,side,index):
    h=n//2
    x=np.fromfile(root/(('R_' if side else 'F_')+suffix+'.bin'),'<c16').reshape(n,n).T
    def pairs(v):return np.stack([v.real,v.imag],axis=-1)
    if index<7:
        d=np.fromfile(root/f'ops_t{t}_diag.bin','<f8').reshape(7,n)[index]
        if side:d=np.roll(d,h)
        return product(pairs(d),pairs(x),True)
    m=np.fromfile(root/f'ops_t{t}_h.bin','<c16').reshape(14,h,h)[index-7].T
    if side:m=m.conj().T
    a,b=x[:h],x[h:]
    if index<14:a,b=b,-a
    y=product(pairs(m),pairs(np.hstack((a,b))))
    return np.concatenate([y[:,:,:n],y[:,:,n:]],axis=1)

def trace(a,b):
    # Each int64 sum is bounded by n^2*(B-1)^2. The remaining
    # long multiplication and sign of the trace use Python integers.
    assert a.shape[1]*a.shape[2]*B**2 < 2**62
    r=s=0
    right=[(x[...,0].T.copy(),x[...,1].T.copy()) for x in b]
    dot=lambda x,y:int(np.einsum('ij,ij->',x,y))
    for i,p in enumerate(a):
        u,v=p[...,0].copy(),p[...,1].copy()
        for j,(x,y) in enumerate(right):
            power=(len(a)+len(b)-2-i-j)*BITS
            r+=(dot(v,y)-dot(u,x))<<power
            s-=(dot(v,x)+dot(u,y))<<power
    den=B**(len(a)+len(b)-6)
    return Fraction(r,den),Fraction(s,den)

def norm(z):return z[0]**2+z[1]**2
def errors(z,exact):
    delta=[Fraction(float(x))-v for x,v in zip(z,exact)]
    return float(norm(delta)/norm(exact))**.5, norm(delta)*10**24>norm(exact)

def main():
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('case,table,index,rational_real,rational_imag,original_rel,original_bad,protected_min_rel,protected_must_fail,alternate_rel,alternate_bad,extended_ref_rel'.split(','))
    for p in sorted(Path('alternate-results').glob('*.log')):
        case=p.stem
        root,=Path(case).glob('s3_nev*')
        batch=(root/'F_b0.bin').exists()
        size=(root/('F_b0.bin' if batch else 'F_single.bin')).stat().st_size
        n=math.isqrt(size//16)
        assert 16*n*n==size and n%4==0
        lines=p.read_text().splitlines()
        for line in lines:
            if not line.startswith('ALTERNATE '):continue
            t,i,re,im=line[10:].split(',')
            key=t+','+i+','
            mask=int(next(x for x in lines if x.startswith('MASK '+key)).split(',')[2])
            t,i=int(t),int(i)
            suffix=f'b{t}' if batch else 'single'
            a=project(root,n,19+t if batch else 24,suffix,False,i%21)
            b=project(root,n,16,suffix,True,i//21)
            exact=trace(a,b)
            old=np.fromfile(p.with_suffix('.bin'),'<f8').reshape(-1,441,2)[t,i]
            floor=sum((Fraction(float(old[k]))-exact[k])**2 for k in [0,1] if mask&(1<<k))
            ref=load(case,t)[i]
            # Only the extended-reference cross-check uses rounded conversion.
            approx=[np.longdouble(str(v.numerator))/np.longdouble(str(v.denominator)) for v in exact]
            referr=np.hypot(ref.real-approx[0],ref.imag-approx[1])/abs(ref)
            w.writerow([case,t,i,*exact,*errors(old,exact),float(floor/norm(exact))**.5,
                        floor*10**24>norm(exact),*errors((re,im),exact),referr])
            sys.stdout.flush()
if __name__=='__main__':main()
