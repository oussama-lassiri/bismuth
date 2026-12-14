"""Measure how much of each error must remain if protected coordinates are fixed."""
import csv, sys
from pathlib import Path
import numpy as np
from finalscore import load,errors
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,table,flagged,fixed_floor_max,fixed_floor_bad,alternate_max_rel,alternate_bad,extra_ms'.split(','))
files=sorted(Path('alternate-results').glob('*.bin'))
assert len(files)==9
for p in files:
    count=6 if p.stem=='751388' else 1
    log=p.with_suffix('.log').read_text().splitlines()
    def parse(prefix,width):
        return np.array([[float(x) for x in line[len(prefix):].split(',')] for line in log if line.startswith(prefix)]).reshape(count,441,width)
    probe=parse('PROBE ',8)
    masks=parse('MASK ',4).astype(int)
    out=np.fromfile(p,'<c16').reshape(count,441)
    assert out.tobytes()==probe[:,:,3:5].copy().tobytes()
    for t,b in enumerate(probe):
        assert np.array_equal(b[:,:2],masks[t,:,:2]) and (b[:,0]==t).all() and (b[:,1]==np.arange(441)).all()
        want=load(p.stem,t)
        # Distance to the closest point with the locked coordinates, even allowing
        # exact (unrounded) values for every unlocked component.
        mask=masks[t,:,2]
        diff=out[t]-want
        floor=np.hypot(diff.real*(mask&1),diff.imag*(mask>>1))/abs(want)
        alt=out[t].copy()
        idx=[]
        for line in log:
            if line.startswith(f'ALTERNATE {t},'):
                _,i,re,im=line.split(',')
                idx.append(int(i))
                alt[int(i)]=complex(float(re),float(im))
        assert np.array_equal(idx,np.flatnonzero((b[:,2]>4096)&(mask!=3)))
        e=errors(alt,want)
        w.writerow([p.stem,t,'+'.join(map(str,idx)) or '-',max(floor),sum(floor>1e-12),e[1],e[3],round(sum(b[idx,7]),4)])
