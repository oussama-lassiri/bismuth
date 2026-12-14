"""One diagnostic RHS. The tightest Bismuth solution is a sensitivity reference only."""
import csv,sys,hashlib
from pathlib import Path
import numpy as np
assert np.finfo(np.longdouble).nmant>52
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha('tight/rhs.bin')=='56c3b618438947753668374461efc82ec69ba3414a75d73b25dffd6ee5543dca'
sap='sap0/prop/Em1Per_n1.s0'
assert sha(sap)=='cf1cd9979bef2a0f944b46baf4e6ca6a15e5d8749f52644f13dd407fef5f2f4a'
def read(p,offset=0):
    x=np.memmap(p,mode='r',dtype='<c16',offset=offset,shape=(48,24**3,4,3))
    assert np.isfinite(x).all()
    return x
def norm(a):
    return np.sqrt(np.sum(abs(a)**2,dtype=np.longdouble))
fields={'bismuth_1e-13':read('tight/x13.bin'),'bismuth_1e-10':read('tight/x10.bin'),
        'bismuth_1e-12':read('tight/x12.bin'),'openqcd_1e-10':read(sap,28)}
ref=next(iter(fields.values()))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('solver,time,full_rel_2,slice_rel_2,proj_rel_2,proj_abs_max,proj_max_over_peak,proj_max_entry_rel,proj_entries_over_1e-12,proj_count'.split(','))
full={k:norm(x-ref)/norm(ref) for k,x in fields.items()}
for t in (16,24):
    basis=np.fromfile(f'operators/s3_nev200/V{t}.bin','<c16').reshape(200,41472)
    left=basis.conj().astype(np.clongdouble)
    def project(x):
        right=x[t].transpose(1,0,2).reshape(4,-1).astype(np.clongdouble)
        return np.einsum('mk,nk->nm',left,right)
    want=project(ref)
    assert (abs(want)>0).all()
    for k,x in fields.items():
        if x is ref:continue
        diff=abs(project(x)-want)
        rel=diff/abs(want)
        assert np.isfinite(rel).all()
        w.writerow([k,t,full[k],norm(x[t]-ref[t])/norm(ref[t]),norm(diff)/norm(want),
                    diff.max(),diff.max()/abs(want).max(),rel.max(),(rel>1e-12).sum(),rel.size])
