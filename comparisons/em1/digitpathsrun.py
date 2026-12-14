"""Keep every original result byte. Run the separate projection diagnostic and check all values."""
import csv, subprocess, sys
from pathlib import Path
import numpy as np
from finalscore import load
dest=Path(sys.argv[1])
dest.mkdir()
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,table,entries,envelope_ms,extra_ms,path_flags,all_flags,locked_changes,ordinary_bad,alternate_bad,ordinary_max_rel,alternate_max_rel,flagged_indices'.split(','))
sparse={'inside':2.**-53,'moderate':2.**-54+2.**-24,'crowd':32*2.**-54+2.**-10}
files=list(Path('alternate-results').glob('*.log'))+list(Path('new-alt').glob('*.log'))
inputs={p.stem:p.with_suffix('.bin') for p in files}
inputs.update({tag:Path(tag)/'dig6.bin' for tag in sparse})
def score(a,b):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert np.all(a[b==0]==0)
    rel=abs(a[b!=0]-b[b!=0])/abs(b[b!=0])
    return sum(rel>np.longdouble('1e-12')),max(rel)
for case in sorted(inputs):
    root,=Path(case).glob('s3_nev*')
    n=4*int(root.name.split('nev')[1])
    batch=case=='751388'
    target=dest/(case+'.bin')
    log=target.with_suffix('.log')
    with log.open('x') as out:
        subprocess.run(['taskset','-c','1-4','paths/bench_openblas','tables','--engine','bismuth',
            '--kind','batch6' if batch else 'single','--data',case,'--n',str(n),'--nev',str(n//4),'--reps','1',
            '--limit',sys.argv[2],'--capture',target],stdout=out,stderr=subprocess.STDOUT,check=True)
    assert target.read_bytes()==inputs[case].read_bytes(),case
    lines=log.read_text().splitlines()
    for t,before in enumerate(np.fromfile(target,'<c16').reshape(-1,441)):
        def part(tag):
            return {int(x.split(',')[1]):x.split(',')[2:] for x in lines if x.startswith(f'{tag} {t},')}
        after=before.copy()
        flags=part('ALTERNATE')
        masks=part('MASK')
        probes=part('PROBE')
        assert len(probes)==len(masks)==441
        change=0
        for i,(r,z) in flags.items():
            after[i]=complex(float(r),float(z))
            for k,(a,b) in enumerate(zip((before[i].real,before[i].imag),(after[i].real,after[i].imag))):
                if int(masks[i][0])&(1<<k) and a.tobytes()!=b.tobytes():change+=1
        if case in sparse:
            u=np.repeat([1.,0.,1.],7)
            v=u.copy()
            v[14]=sparse[case]
            ref=-np.outer(u,v).ravel()
        else:ref=load(case,t)
        nbad,m=score(before,ref)
        fix,err=score(after,ref)
        cost=next(x.split(',')[1] for x in lines if x.startswith(f'ENVELOPE {t},'))
        w.writerow([case,t,441,cost,round(sum(float(probes[i][-1]) for i in flags),4),len(part('PATH')),len(flags),
                    change,nbad,fix,m,err,'+'.join(map(str,flags)) or '-'])
        sys.stdout.flush()
