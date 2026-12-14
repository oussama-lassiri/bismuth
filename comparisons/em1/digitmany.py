"""Escalate from one lost term to many paths that all err in the same direction.
Uses one active output row and many active input columns and reverse rows.
"""
from pathlib import Path
import numpy as np
import subprocess, sys, csv

name = sys.argv[1]
n = 256
h = n//2
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('screen,paths,goal,got,alt,ratio,bad,flags,alternate_bad,maximum,alternate_maximum'.split(','))
for count in (1,16,32,64,96,128):
    dest = Path('many'+str(count))
    root = dest/'s3_nev64'
    if name=='norm':
        root.mkdir(parents=True)
        f = np.zeros((n,n),dtype='<c16')
        r = np.zeros_like(f)
        f[:35,:count] = 1
        r[:count,0] = 1
        f.T.tofile(root/'F_single.bin')
        r.T.tofile(root/'R_single.bin')
        for t in (16,24):
            blocks = np.tile(np.eye(h,dtype='<c16'),(14,1,1))
            if t==24:
                blocks[7,0,:35] = [1]+[2.**-54]*32+[-1,2.**-10]
                blocks[7,:35,0] = blocks[7,0,:35]
            blocks.transpose(0,2,1).tofile(root/f'ops_t{t}_h.bin')
            np.ones((7,n),dtype='<f8').tofile(root/f'ops_t{t}_diag.bin')
    src = np.repeat([1.,0.,1.],7)
    sink = src.copy()
    sink[14] = 2.**-10 + 2.**-49
    goal = -count*np.outer(src,sink).ravel()
    def run(exe,label):
        with (dest/(label+'.log')).open('x') as log:
            subprocess.run(['taskset','-c','1-4',exe,'tables','--engine','bismuth',
                '--kind','single','--data',dest,'--n','256','--nev','64','--reps','1',
                '--limit','4096','--capture',dest/(label+'.bin')],check=True,stdout=log,stderr=subprocess.STDOUT)
    if name=='norm':
        for mode in ('combined','dig6'):
            run(mode+'/table/bench_openblas',mode)
    run('paths/'+name+'/bench_openblas',name)
    assert (dest/'combined.bin').read_bytes()==(dest/'dig6.bin').read_bytes()==(dest/(name+'.bin')).read_bytes()
    got = np.fromfile(dest/(name+'.bin'),'<c16')
    alt = got.copy()
    flags = 0
    ratio = None
    for line in (dest/(name+'.log')).read_text().splitlines():
        if line.startswith('ALTERNATE 0,'):
            _,idx,re,im = line[10:].split(',')
            alt[int(idx)] = complex(float(re),float(im))
            flags += 1
        if line.startswith('PROBE 0,14,'):
            ratio = float(line.split(',')[2])
    def score(y):
        assert y.shape==goal.shape and np.isfinite(y).all() and (y[goal==0]==0).all()
        nz = goal!=0
        err = abs(goal[nz]-y[nz])/abs(goal[nz])
        return sum(err>1e-12),max(err)
    b,x = score(got)
    a,y = score(alt)
    writer.writerow([name,count,goal[14],got[14].real,alt[14].real,ratio,b,flags,a,x,y])
    sys.stdout.flush()
