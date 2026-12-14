"""Audit each saved sensitivity output and include the warm verification count."""
import csv,hashlib,sys,re
from pathlib import Path
import numpy as np
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,pass,engine,ms,peak_mib,checked,max_abs,max_rel,worst,count_gt_1e-12,bad_indices,verify_ms,re,im,sha256'.split(','))
p=np.r_[0:7,14:21,7:14]
for raw in sorted(Path('stress').glob('*.bin')):
    name,order,engine,_=raw.name.split('.')
    a,b=np.loadtxt(name+'.ref',delimiter=',',dtype=np.longdouble).T
    want=(a+1j*b).reshape(21,21)[np.ix_(p,p)].ravel()
    got=np.fromfile(raw,'<c16')
    assert got.size==441 and np.isfinite(got).all() and (abs(want)>0).all() and np.isfinite(want).all()
    err=abs(got-want)
    ratio=err/abs(want)
    bad=np.flatnonzero(ratio>1e-12)
    log=raw.with_suffix('.log').read_text()
    def value(key):
        a=re.findall(r'\b'+key+r'=([\d.]+)',log)
        return a[-1] if a else '-'
    w.writerow([name,order,engine,value('median_ms'),value('vmhwm_mib'),len(got),max(err),max(ratio),int(ratio.argmax()),len(bad),'+'.join(map(str,bad)) or '-',value('verify_ms'),value('real'),value('imag'),hashlib.sha256(raw.read_bytes()).hexdigest()])
