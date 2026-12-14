"""Audit two diagnostic runs. No benchmarking or hardware inference from the self-tests."""
from pathlib import Path
import math,hashlib,sys
import numpy as np

def require(test,reason):
    if not test:raise ValueError(reason)

def audit(log,sources,dim=800,width=16):
    rows=[]
    latest=[]
    records=[]
    expected=iter((s,j) for s in sources for j in range(0,dim,width))
    for line in log.splitlines():
        if not line.startswith(('RHS ','BATCH ')):continue
        values=dict(x.split('=',1) for x in line.split()[1:])
        if line.startswith('RHS '):
            rel=float(values['rel'])
            require(int(values['local'])==len(latest),'out of order or duplicate RHS')
            require(math.isfinite(rel) and 0<=rel<=1e-10,'failed true residual')
            latest.append(rel)
        else:
            s,j=int(values['source']),int(values['base'])
            require(next(expected,None)==(s,j),'batch order mismatch')
            require(len(latest)==int(values['width'])==min(width,dim-j),'incomplete batch')
            require(max(latest)==float(values['max']) and int(values['rc'])==0,'bad batch status')
            counts=int(values['matvecs']),int(values['restarts'])
            require(min(counts)>=0,'missing convergence counts')
            records.append((s,j,counts))
            rows.extend(latest)
            latest=[]
    require(not latest and next(expected,None) is None,'truncated log')
    require(len(rows)==dim*len(sources),'missing solutions')
    return rows,records

def matrices(a,b,dim=800,lt=48):
    shape=(lt,dim,dim)
    for p in (a,b):require(p.stat().st_size==16*lt*dim*dim,'wrong length')
    left,right=(np.memmap(p,mode='r',dtype='<c16',shape=shape) for p in (a,b))
    hashes=hashlib.sha256(),hashlib.sha256()
    for t,(x,y) in enumerate(zip(left,right)):
        for f,h in zip((x,y),hashes):
            require(np.isfinite(f).all(),f'nonfinite tau at sink {t}')
            h.update(f)
        require(np.array_equal(x.view('u8'),y.view('u8')),f'changed output bits at sink {t}')
    return hashes[0].hexdigest()

if __name__=='__main__':
    bc,mass,a,b=sys.argv[1:]
    require(bc in ('opn','per') and mass in ('charm','light'),'unknown cell')
    sources=(16,) if bc=='opn' else (16,24)
    dirs=[Path(a),Path(b)]
    require(not dirs[0].samefile(dirs[1]),'same directory')
    logs=[(p/'audit.log').read_text() for p in dirs]
    for log in logs:
        require(log.count('RESULT what=gpu_slice ')==len(sources),'incomplete slice logs')
        for s in sources:
            match=[line for line in log.splitlines() if line.startswith(f'RESULT what=gpu_slice bc={bc} quark={mass} nev=200 ') and f' t_src={s} rhs=800 ' in line]
            require(len(match)==1 and 'sinks_projected=48' in match[0],'wrong cell')
        require('RESULT what=gpu_resources ' in log,'missing completion')
    runs=[audit(log,sources) for log in logs]
    require(runs[0]==runs[1],'convergence or residual changed')
    print('solutions',len(runs[0][0]),'max_true_residual',max(runs[0][0]))
    for s in sources:
        name=f'tau_{bc}_{mass}_nev200_t{s}.bin'
        print(name,matrices(*(p/name for p in dirs)))
