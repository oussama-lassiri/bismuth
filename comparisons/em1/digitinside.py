"""One active trace location. No cancellation between partial trace sums is possible."""
from pathlib import Path
import numpy as np
import subprocess,csv,sys
n=160
h=n//2
dest=Path("inside")
dest.mkdir()
root=dest/'s3_nev40'
root.mkdir()
tiny=2.**-54
f=np.zeros((n,n),dtype='<c16')
f[:4,0]=1
r=np.zeros_like(f)
r[0,0]=1
f.T.tofile(root/'F_single.bin')
r.T.tofile(root/'R_single.bin')
weights=np.ones((7,n),dtype='<f8')
for t in (16,24):
    blocks=np.tile(np.eye(h,dtype='<c16'),(14,1,1))
    if t==24:
        blocks[7,0,:4]=[1,tiny,-1,tiny]
        blocks[7,:4,0]=blocks[7,0,:4]
    blocks.transpose(0,2,1).tofile(root/f'ops_t{t}_h.bin')
    weights.tofile(root/f'ops_t{t}_diag.bin')
# B_00 = 1 or 0, depending on whether the source swaps the two halves.
source=np.repeat([1.,0.,1.],7)
sink=source.copy()
sink[14]=2*tiny
want=-np.outer(source,sink).ravel()
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('engine,entry,expected,observed_re,observed_im,relative,wrong,zeros,mask,partial_ratio'.split(','))
out=None
for name in ['original','combined','dig6','blis-outer','ob-outer','mkl-outer','audit','force']:
    vendor='-' in name
    exe='vendor3/bench_openblas' if vendor else name+'/table/bench_openblas'
    if name in ['audit','force']:exe='protected/alternate/bench_openblas'
    with (dest/(name+'.log')).open('x') as log:
        subprocess.run(['taskset','-c','1-4',exe,'tables','--engine',name if vendor else 'bismuth',
            '--kind','single','--data',dest,'--n','160','--nev','40','--reps','1',
            '--limit','0.5' if name=='force' else '4096','--capture',dest/(name+'.bin')],check=True,stdout=log,stderr=subprocess.STDOUT)
    got=np.fromfile(dest/(name+'.bin'),'<c16')
    assert got.shape==want.shape and np.isfinite(got).all()
    if name=='original':out=got.tobytes()
    if not vendor:assert got.tobytes()==out
    mask=ratio='-'
    if name in ['audit','force']:
        lines=(dest/(name+'.log')).read_text().splitlines()
        mask=next(x for x in lines if x.startswith('MASK 0,14,')).split(',')[2]
        ratio=next(x for x in lines if x.startswith('PROBE 0,14,')).split(',')[2]
        if name=='force':
            for line in lines:
                if line.startswith('ALTERNATE '):
                    _,pos,re,im=line[10:].split(',')
                    got[int(pos)]=complex(float(re),float(im))
    assert np.all(got[want==0]==0)
    err=abs(got-want)
    w.writerow([name,14,want[14],got[14].real,got[14].imag,err[14]/abs(want[14]),
                sum(err>abs(want)*1e-12),sum(want==0),mask,ratio])
    sys.stdout.flush()
