"""Replay the two independent width controls in WIDTH_20261215.md.

Run inside an already pinned allocation. Supply the stream and vendor
bench_openblas executables, the LP64 OpenBLAS library matching its ABI
and a fresh output directory. Both executables may be the v4 stream driver.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def telemetry():
    root=Path("/sys/devices/system/cpu")
    paths=root.glob("cpu*/thermal_throttle/*throttle_count")
    return dict(load=os.getloadavg(),time=time.time(),throttle={str(p):p.read_text().strip() for p in paths if os.access(p,os.R_OK)})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root,n):
    import numpy as np
    d=root/f's3_nev{n//4}'
    d.mkdir()
    rng=np.random.default_rng(38015171+n)
    def z(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(n)
    for name in ['F','R']:
        z((n,n)).astype('<c16').tofile(d/f'{name}_single.bin')
    for tag in ['t16','t24']:
        rng.uniform(-1,1,(7,n)).astype('<f8').tofile(d/f'ops_{tag}_diag.bin')
        b=z((14,n//2,n//2))
        for i in range(3 if n==276 else 6):
            b[i]=(-1)**i*1j*b[13-i]
        if n==388 and tag=='t24':
            b[-1,-1,-1]=2**-65+0.125j
        b.astype('<c16').tofile(d/f'ops_{tag}_h.bin')
    return d

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['stream','vendor','library','out']:
        parser.add_argument(key,type=Path)
    parser.add_argument('--reverse',action='store_true')
    a=parser.parse_args()
    affinity=sorted(os.sched_getaffinity(0))
    budget=len(affinity)
    if not 0<budget<=6:
        parser.error('Use an already pinned allocation of 1–6 CPUs.')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import numpy as np
    import check_tables
    if np.finfo(np.longdouble).nmant<63:
        parser.error('Extended precision unavailable')
    paths=[a.stream,a.vendor,a.library]
    if any(p.name!='bench_openblas' for p in paths[:2]):
        parser.error('Use the bench_openblas comparison drivers.')
    a.out.mkdir()
    dims,order=([388,276],['ob-outer','stream','ob-inner']) if a.reverse else ([276,388],['stream','ob-inner','ob-outer'])
    inputs={n:generate(a.out,n) for n in dims}
    def hashes():
        return {str(p):digest(p) for p in paths+sorted(a.out.glob('s3_nev*/*.bin'))}
    meta=dict(affinity=affinity,order=order,numpy=np.__version__,hashes=hashes(),source='generated holdout')
    (a.out/'metadata.json').write_text(json.dumps(meta,indent=2))
    env=dict(os.environ,KB_OPENBLAS=str(a.library.resolve()))
    captures=[]
    with (a.out/'raw.jsonl').open('x') as raw:
        for n in dims:
            for i in range(4):
                for name in order[::(-1)**i]:
                    capture=a.out/f'{n}.{i}.{name}.bin'
                    ours=name=='stream'
                    cmd=[str((a.stream if ours else a.vendor).resolve()),'tables','--engine','bismuth' if ours else name,
                         '--kind','single','--data',str(a.out),'--nev',str(n//4),'--n',str(n),
                         '--round',str(i),'--reps','3','--capture',str(capture)]
                    before=telemetry()
                    start=time.monotonic()
                    result=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                    elapsed=time.monotonic()-start
                    after=telemetry()
                    capture.with_suffix('.log').write_text(result.stdout)
                    result.check_returncode()
                    output=result.stdout.split('RESULT what=tables ')[-1].strip()
                    fields=dict(re.findall(r'(\w+)=(\S+)',output))
                    if int(fields['pool_threads' if ours else 'worker_threads'])!=budget:
                        raise ValueError('worker count mismatch')
                    if not ours and int(fields['vendor_threads'])!=(1 if name=='ob-outer' else budget):
                        raise ValueError('vendor count mismatch')
                    if capture.stat().st_size!=441*16 or int(fields['n'])!=n or int(fields['reps'])!=3:
                        raise ValueError('incomplete cell')
                    print(json.dumps(dict(cmd=cmd,before=before,after=after,output=output,wall=elapsed,sha=digest(capture))),file=raw,flush=True)
                    captures.append((n,name,capture))
    if hashes()!=meta['hashes']:
        raise ValueError('changed binary or input')
    refs={n:check_tables.reference(d,n,'single',0) for n,d in inputs.items()}
    failed=False
    seen={}
    for n,name,p in captures:
        x=np.fromfile(p,'<c16')
        ref=refs[n]
        if not (np.isfinite(x).all() and np.isfinite(ref).all()):
            raise ValueError('nonfinite table')
        diff=abs(x-ref)
        err=np.divide(diff,abs(ref),where=ref!=0,out=np.where(diff>0,np.inf,0.).astype(np.longdouble))
        np.savetxt(p.with_suffix('.csv'),np.column_stack([diff,err]),delimiter=',',header='absolute,relative')
        unstable=seen.setdefault((n,name),digest(p))!=digest(p)
        failed |= unstable or bool(np.any(err>1e-12))
        print(p.name,max(err),'misses',np.flatnonzero(err>1e-12).tolist(),'unstable',unstable)
    return int(failed)


if __name__=='__main__':
    raise SystemExit(main())
