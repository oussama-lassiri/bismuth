from pathlib import Path
import numpy as np
import sys
import csv
dst=Path(sys.argv[1])
order=np.r_[0:7,14:21,7:14]
def err(got,ref):
    assert (abs(ref)>0).all()
    r=abs(got-ref)/abs(ref)
    assert np.isfinite(r).all()
    return (float(r.max()),int(r.argmax()),len(np.where(r>1e-12)[0]))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,table,flagged,extra_ms,max_rel,worst,count_gt_1e-12,after_max_rel,after_worst,after_count_gt_1e-12'.split(','))
for p in sorted(Path('trials').glob('*.bin')):
    seed=int(p.name.split('.')[0])
    count=6 if seed==751388 else 1
    raw=np.array([[float(v) for v in x[6:].split(',')] for x in p.with_suffix('.log').read_text().splitlines() if x.startswith('PROBE ')])
    out=np.fromfile(p,'<c16').reshape(count,441)
    for t,b in enumerate(raw.reshape(count,441,8)):
        assert (b[:,0]==t).all() and (b[:,1]==np.arange(441)).all()
        f=Path(f'{seed+t}.ref')
        if not f.exists(): f=dst/f
        a,i=np.loadtxt(f,delimiter=',',dtype=np.longdouble).T
        want=(a+1j*i).reshape(21,21)[np.ix_(order,order)].ravel()
        idx=np.flatnonzero(b[:,2]>4096)
        assert np.array_equal(b[:,5]+1j*b[:,6],out[t])
        w.writerow([seed,t,'+'.join(map(str,idx)) or '-',round(float(sum(b[idx,7])),4),*err(b[:,3]+1j*b[:,4],want),*err(out[t],want)])
