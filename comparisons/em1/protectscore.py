"""Audit masked re-projection with the same references and all unchanged components."""
import csv, sys
from pathlib import Path
import numpy as np
from finalscore import load,errors
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,table,protected_re,protected_im,screen,blocked_component_changes,extra_ms,before_max_rel,before_bad,after_max_rel,after_bad'.split(','))
files=sorted(Path('protected-results').glob('*.bin'))
assert len(files)==9
for p in files:
    count=6 if p.stem=='751388' else 1
    log=p.with_suffix('.log').read_text().splitlines()
    def parse(prefix,width):
        return np.array([[float(x) for x in line[len(prefix):].split(',')] for line in log if line.startswith(prefix)]).reshape(count,441,width)
    probe=parse('PROBE ',8)
    masks=parse('MASK ',4).astype(int)
    out=np.fromfile(p,'<c16').reshape(count,441)
    for t,b in enumerate(probe):
        assert np.array_equal(b[:,:2],masks[t,:,:2]) and (b[:,0]==t).all() and (b[:,1]==np.arange(441)).all()
        before=b[:,3:5].copy().view(np.complex128).ravel()
        after=b[:,5:7].copy().view(np.complex128).ravel()
        assert after.tobytes()==out[t].tobytes()
        if p.stem in ('paired','perturbed','751388','607321','378751'):
            ref='combined-results/'+p.stem+'.0.combined.bin'
            assert before.tobytes()==np.fromfile(ref,'<c16').reshape(count,441)[t].tobytes()
        protected,delta=masks[t,:,2:].T
        flagged=np.flatnonzero(b[:,2]>4096)
        changes=sum(int(x).bit_count() for x in protected & delta)
        for k in (0,1):
            idx=(protected&(1<<k))!=0
            assert b[idx,3+k].tobytes()==b[idx,5+k].tobytes()
        want=load(p.stem,t)
        a,c=errors(before,want),errors(after,want)
        w.writerow([p.stem,t,sum(protected&1),sum(protected>>1),'+'.join(map(str,flagged)) or '-',changes,
                    round(sum(b[flagged,7]),4),a[1],a[3],c[1],c[3]])
