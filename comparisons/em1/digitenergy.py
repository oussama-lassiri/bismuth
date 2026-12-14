"""Count selections on unmodified captures before paying for any new reprojections."""
from pathlib import Path
import numpy as np
import csv,sys
def factors(root,t,n,channel):
    h = n//2
    d = np.fromfile(root/f'ops_t{t}_diag.bin','<f8').reshape(7,n)
    b = np.fromfile(root/f'ops_t{t}_h.bin','<c16').reshape(14,h,h)
    r = np.vstack([d**2,np.tile((abs(b)**2).sum(axis=1),(1,2))])
    peak = np.amax(abs(channel.reshape(2,h,2,h)),axis=-1)**2
    wt = r.reshape(21,2,h,1)*peak
    return np.max(wt,axis=2),np.sum(wt,axis=2)
def bounds(root,t,n,suffix):
    f,r = [np.fromfile(root/f'{x}_{suffix}.bin','<c16') for x in ('F','R')]
    # For each output row, use the opposite column at the same trace index.
    a,b = factors(root,t,n,r),factors(root,16,n,f)
    flip = np.repeat([0,1,0],7)
    z = np.zeros((3,21,21))
    for i in [0,1]:
        for j in [0,1]:
            x,s = [v[:,i,:][:,j^flip].T for v in a]
            y,two = [v[:,j,:][:,i^flip] for v in b]
            z = np.maximum(z,[x*y,np.maximum(x*two,y*s),s*two])
    return np.sqrt(z.reshape(3,441))
w = csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['case','table','entries','peak','one_axis','both_axes'])
files = [(p,p.stem) for p in sorted(Path('path-norm').glob('*.log'))]
files += [(p,p.parent.name) for p in sorted(Path('.').glob('many*/norm.log'))]
for path,case in files:
    root, = Path(case).glob('s3_nev*')
    n = 4*int(root.name.split('nev')[1])
    data = np.fromfile(path.with_suffix('.bin'),'<c16').reshape(-1,441)
    lines = path.read_text().splitlines()
    for t,out in enumerate(data):
        m = bounds(root,19+t if len(data)>1 else 24,n,f'b{t}' if len(data)>1 else 'single')
        partial = np.array([float(x.split(',')[2]) for x in lines if x.startswith(f'PROBE {t},')])
        old = [int(x.split(',')[1]) for x in lines if x.startswith(f'PATH {t},')]
        flag = (m>0)&(m*(n*2.**-53)>=1e-12*abs(out))
        assert np.flatnonzero(flag[0]).tolist()==old,case
        total = flag | (partial>4096)
        assert not (total[:-1] & ~total[1:]).any()
        w.writerow([case,t,441,*total.sum(axis=1)])
