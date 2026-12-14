"""Measure every output against the independently projected extended-precision table."""
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np
import re
import sys
refs = Path(sys.argv[1])
order=np.r_[0:7,14:21,7:14]
def ref(case,table):
    path=Path('control.ref') if case=='control' else refs/f'{int(case)+table}.ref'
    a,b=np.loadtxt(path,delimiter=',',dtype=np.longdouble).T
    want=(a+1j*b).reshape(21,21)[np.ix_(order,order)].ravel()
    assert np.isfinite(want).all() and (abs(want)>0).all()
    return want
def error(out,want):
    assert np.isfinite(out).all()
    absolute=abs(out-want)
    ratio=absolute/abs(want)
    bad=np.flatnonzero(ratio>1e-12)
    return [float(absolute.max()),float(ratio.max()),int(ratio.argmax()),len(bad),'+'.join(map(str,bad)) or '-']
def rows(path):
    case,rep,engine,_=path.name.split('.')
    count=6 if case=='751388' else 1
    data=np.fromfile(path,'<c16').reshape(count,441)
    log=path.with_suffix('.log').read_text()
    if engine=='probe':
        probes=np.array([[float(x) for x in l[6:].split(',')] for l in log.splitlines() if l.startswith('PROBE ')],np.longdouble).reshape(count,441,8)
        for t,tab in enumerate(probes):
            assert (tab[:,0]==t).all() and (tab[:,1]==np.arange(441)).all()
            before=tab[:,3].astype(float)+1j*tab[:,4].astype(float)
            after=tab[:,5].astype(float)+1j*tab[:,6].astype(float)
            assert np.array_equal(after,data[t])
            want=ref(case,t)
            idx=np.flatnonzero(tab[:,2]>4096)
            yield [case,t,'+'.join(map(str,idx)) or '-',round(float(sum(tab[idx,7])),3),*error(before,want),*error(after,want)]
    else:
        def value(k):
            return re.search(r'\b'+k+r'=([\d.]+)',log).group(1)
        w=np.vstack([ref(case,t) for t in range(count)])
        yield [case,rep,engine,value('median_ms'),value('vmhwm_before_compute_mib'),value('vmhwm_mib'),data.size,*error(data.ravel(),w.ravel()),sha256(path.read_bytes()).hexdigest()]
fields='max_abs,max_rel,worst,count_gt_1e-12,indices'
with open('timings.csv','w') as f,open('probe.csv','w') as h:
    f.write('case,pass,engine,ms,input_hwm_mib,peak_mib,entries,'+fields+',output_sha256\n')
    h.write('case,table,selected,extra_ms,'+fields+','+','.join('after_'+x for x in fields.split(','))+'\n')
    for p in sorted(Path('matched').glob('*.bin')):
        if p.name.startswith('control.') and not Path('control.ref').stat().st_size: continue
        csv.writer(h if '.probe.' in p.name else f,lineterminator='\n').writerows(rows(p))
