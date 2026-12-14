"""Use identical openQCD spin components on the two reconstructed basis slices."""
from pathlib import Path
import numpy as np
import csv, hashlib, subprocess, os
assert np.finfo(np.longdouble).nmant>52
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
solutions=[Path(f'sap{i}/prop/Em1Per_n1.s0') for i in range(2)]
x=np.fromfile(solutions[0],'<c16',offset=28).reshape(48,24**3,4,3)
assert np.isfinite(x).all()
engines=['project','ob','blis','original','mkl']
folder=Path('projection')
folder.mkdir()
with open('projection.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('slice,width,data,pass,position,engine,cold_ms,warm1_ms,warm2_ms,warm3_ms,peak_kib,max_rel,max_abs,over_1e-12,input_sha256,output_sha256'.split(','))
    for t in (16,24):
        a=np.fromfile(f'operators/s3_nev200/V{t}.bin','<c16').reshape(200,41472)
        spins=x[t].transpose(1,0,2).reshape(4,-1)
        rng=np.random.default_rng(81516+t)
        b=np.concatenate((spins,1e-5*(rng.normal(size=(60,41472))+1j*rng.normal(size=(60,41472)))))
        source=folder/f'{t}.in'
        with source.open('xb') as raw:
            a.tofile(raw);b.tofile(raw)
        digest=sha(source)
        want=np.einsum('mk,nk->nm',a.conj().astype(np.clongdouble),b.astype(np.clongdouble))
        assert np.isfinite(want).all() and (abs(want)>0).all()
        env=dict(os.environ,OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',BLIS_NUM_THREADS='2',MKL_DYNAMIC='FALSE',MKL_INTERFACE_LAYER='LP64',MKL_THREADING_LAYER='GNU')
        for n in (4,5,64):
            for rep in range(4):
                for pos,engine in enumerate(np.roll(engines,rep//2)[::(-1)**rep]):
                    out=folder/f'{t}.{n}.{rep}.{engine}'
                    args=['taskset','-c','5-6',f'{engine}/proj/bench_openblas',str(n),source,out]
                    rows=subprocess.check_output(args,env=env,text=True).splitlines()
                    assert len(rows)==4
                    got=np.fromfile(out,'<c16').reshape(n,200)
                    err=abs(got-want[:n])
                    rel=err/abs(want[:n])
                    assert np.isfinite(rel).all()
                    w.writerow([t,n,'sap' if n==4 else 'mixed',rep,pos,engine,*[r.split(',')[1] for r in rows],rows[-1].split(',')[2],max(rel.ravel()),max(err.ravel()),(rel>1e-12).sum(),digest,sha(out)])
                    f.flush()
