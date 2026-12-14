"""Re-audit every captured output. Treat the two candidate-only sweeps separately."""
from pathlib import Path
import csv, hashlib, re, sys
import numpy as np

def load(case, table):
    name = case if not case.isdigit() else str(int(case) + table)
    p = Path(name+'.ref')
    if not p.exists(): p = Path('refs') / p
    a,b = np.loadtxt(p,delimiter=',',dtype=np.longdouble).T
    order = np.r_[0:7,14:21,7:14]
    return (a+1j*b).reshape(21,21)[np.ix_(order,order)].ravel()

def errors(got, expected):
    assert np.isfinite(got).all() and np.isfinite(expected).all() and (abs(expected)>0).all()
    diff=abs(got-expected)
    relative=diff/abs(expected)
    bad=np.flatnonzero(relative>1e-12)
    return [max(diff), max(relative), int(relative.argmax()),len(bad),'+'.join(map(str,bad)) or '-']

def score(folder):
    files=sorted(Path(folder).glob('*.bin'))
    assert len(files)=={'replayed':36,'fresh-results':56,'norm-results':16,'long-results':8,'control-results':20}.get(folder,12),folder
    for p in files:
        case,rep,engine,_=p.name.split('.')
        x=p.read_bytes()
        if engine in ('isolated','combined','original','normal'):
            ref='stress/'+case+'.0.profile.bin' if case in ('paired','perturbed') else 'matched/'+case+'.0.original.bin'
            if folder=='fresh-results':ref=folder+'/'+case+'.0.original.bin'
            assert x==Path(ref).read_bytes(),p
        got=np.frombuffer(x,'<c16')
        count=6 if case=='751388' else 1
        assert got.size==count*441
        want=np.concatenate([load(case,t) for t in range(count)])
        log=p.with_suffix('.log').read_text()
        def value(key):
            return re.findall(r'\b'+key+r'=([\d.]+)',log)[-1]
        assert re.search(r'\b(?:pool|worker)_threads=4\b',log)
        if '-' in engine:
            assert value('vendor_threads')==('1' if engine.endswith('-outer') else '4')
        yield [case,rep,engine,value('median_ms'),value('vmhwm_before_compute_mib'),value('vmhwm_mib'),
               got.size,*errors(got,want),hashlib.sha256(x).hexdigest()]

if __name__=='__main__':
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('case,pass,engine,ms,input_hwm_mib,peak_mib,entries,max_abs,max_rel,worst,count_gt_1e-12,indices,output_sha256'.split(','))
    for folder in sys.argv[1:]:
        writer.writerows(score(folder))
