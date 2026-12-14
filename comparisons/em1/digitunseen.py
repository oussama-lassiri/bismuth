"""Dyadic cancellation at a held-out position with a random complex phase.
Only the selected row of a single paired operator participates in the trace.
"""
import csv
from pathlib import Path
import random
import subprocess
import sys
import numpy as np

rng = random.Random(580733)
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow('case,n,op,row,column,unit,phase,p,q,tail,entries,zeros,flags,before_bad,alternate_bad,before_max,alternate_max'.split(','))
for trial in range(12):
    n = [172,228,284,316][trial % 4]
    h = n // 2
    op = rng.randrange(7)
    p = 1 << rng.randrange(5)
    q = rng.randrange(2,min(64,h-2*p))
    tail = rng.randrange(12,52)
    tiny = p * 2.**-54
    terms = [1.]*p + [tiny]*q + [-1.]*p + [2.**-tail]
    row = rng.randrange(len(terms))
    col = rng.randrange(h)
    unit = rng.choice([1+0.5j,0.5-1j,-1-0.5j,-0.5+1j])
    phase = rng.choice([1,-1,1j,-1j])
    dest = Path('blind-'+str(trial))
    root = dest / ('s3_nev'+str(n//4))
    root.mkdir(parents=True)
    f = np.zeros((n,n),dtype='<c16')
    r = np.zeros_like(f)
    f[:len(terms),col] = unit
    r[col,row] = phase
    f.T.tofile(root/'F_single.bin')
    r.T.tofile(root/'R_single.bin')
    for t in (16,24):
        blocks = np.tile(np.eye(h,dtype='<c16'),(14,1,1))
        if t==24:
            blocks[7+op,row,:len(terms)] = terms
            blocks[7+op,:len(terms),row] = terms
        blocks.transpose(0,2,1).tofile(root/f'ops_t{t}_h.bin')
        np.ones((7,n),dtype='<f8').tofile(root/f'ops_t{t}_diag.bin')
    u = np.repeat([1.,0.,1.],7)
    v = u.copy()
    # The integer numerator fits exactly even after aligning both terms.
    v[14+op] = q*tiny+2.**-tail
    goal = -np.outer(u,v).ravel()*unit*phase
    engines = ['combined/table','dig6/table','paths/norm']
    if trial%2: engines.reverse()
    for path in engines:
        name = path.split('/')[0]
        with (dest/(name+'.log')).open('x') as log:
            subprocess.run(['taskset','-c','1-4',path+'/bench_openblas','tables','--engine','bismuth',
                '--kind','single','--data',dest,'--n',str(n),'--nev',str(n//4),'--reps','1',
                '--limit','4096','--capture',dest/(name+'.bin')],check=True,stdout=log,stderr=subprocess.STDOUT)
    assert (dest/'combined.bin').read_bytes()==(dest/'dig6.bin').read_bytes()==(dest/'paths.bin').read_bytes()
    before = np.fromfile(dest/'paths.bin','<c16')
    after = before.copy()
    flags = set()
    for line in (dest/'paths.log').read_text().splitlines():
        if line.startswith('ALTERNATE 0,'):
            _,idx,re,im = line[10:].split(',')
            assert idx not in flags
            flags.add(idx)
            after[int(idx)] = complex(float(re),float(im))
    def score(y):
        assert y.shape==goal.shape and np.isfinite(y).all() and (y[goal==0]==0).all()
        nz = goal!=0
        err = abs(goal[nz]-y[nz])/abs(goal[nz])
        return sum(err>1e-12),max(err)
    b,x = score(before)
    a,y = score(after)
    writer.writerow([trial,n,op,row,col,unit,phase,p,q,tail,len(goal),sum(goal==0),len(flags),b,a,x,y])
    sys.stdout.flush()
