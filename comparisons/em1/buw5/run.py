"""Private BUW stage 3 comparison. Never send or modify input files."""
import gc, argparse, csv, hashlib, json, os, platform, re, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from reference import reference
from input import write
from verify_input import verify
from review import RUSTC, SOURCE_IDS, BUILD_SOURCES, INTEGRATED

def sha(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''): d.update(part)
    return d.hexdigest()

def command(engine,args,log):
    tag=engine if engine in SOURCE_IDS or engine=='profile' else ('stream' if engine=='compensated' else 'previous')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_DYNAMIC='FALSE',MKL_THREADING_LAYER='GNU',MKL_INTERFACE_LAYER='LP64')
    # Leave the thread count to the backend API and verify the getter in the child.
    for key in ['BLIS_NUM_THREADS','BLIS_JC_NT','BLIS_IC_NT','BLIS_JR_NT','BLIS_IR_NT','BLIS_PC_NT']:
        env.pop(key,None)
    start=time.monotonic()
    with log.open('x') as out:
        subprocess.run([f'build/{tag}/bench_openblas',*map(str,args)],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    return time.monotonic()-start

def smoke(root,n):
    h=n//2
    root.mkdir()
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'source'
        write(path,n,346783 if n==160 else 997521,'profile')
        with path.open('rb') as f:
            for a in ('F','R'): np.fromfile(f,'<c16',n*n).tofile(root/f'{a}_single.bin')
            m=np.fromfile(f,'<c16',28*h*h).reshape(2,14,h,h)
            d=np.fromfile(f,'<f8',14*n).reshape(2,7,n)
        for side,t in enumerate((24,16)):
            x=np.roll(m[side],7,axis=0)
            (x.conj().transpose(0,2,1) if side else x).tofile(root/f'ops_t{t}_h.bin')
            (np.roll(d[side],h,axis=1) if side else d[side]).tofile(root/f'ops_t{t}_diag.bin')

def audit(root,n,kind):
    # Reorder native D,Cross,Paired to the independent dense reference's D,Paired,Cross.
    p=np.r_[0:7,14:21,7:14]
    h=n//2
    for table in range(6 if kind=='batch6' else 1):
        suffix='gen1300' if n==1300 else f'b{table}' if kind=='batch6' else 'single'
        tags=('gA','gB') if n==1300 else (f't{19+table}' if kind=='batch6' else 't24','t16')
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'table'
            with raw.open('wb') as out:
                for a in ('F','R'): np.fromfile(root/f'{a}_{suffix}.bin','<c16').reshape(n,n).tofile(out)
                for side,t in enumerate(tags):
                    m=np.fromfile(root/f'ops_{t}_h.bin','<c16').reshape(14,h,h)
                    if side:m=m.conj().transpose(0,2,1)
                    np.roll(m,7,axis=0).tofile(out)
                for side,t in enumerate(tags):
                    w=np.fromfile(root/f'ops_{t}_diag.bin','<f8').reshape(7,n)
                    (np.roll(w,h,axis=1) if side else w).tofile(out)
            yield reference(raw,n,range(441)).reshape(21,21)[np.ix_(p,p)].ravel()
            gc.collect()  # Drop the closure over this pair before projecting the next table.

def telemetry():
    def read(paths):
        values={}
        for path in paths:
            try:values[str(path)]=int(path.read_text().strip())
            except (OSError,ValueError):pass
        return values
    return dict(time=time.time(),load=os.getloadavg(),thermal=read(Path('/sys/class/thermal').glob('thermal_zone*/temp')),
                throttle=read(Path('/sys/devices/system/cpu').glob('cpu*/thermal_throttle/*throttle_count')))

def assess(before,after):
    a,b=before['throttle'],after['throttle']
    if not a or a.keys()!=b.keys():return 'unavailable'
    if any(b[k]<a[k] for k in a):return 'reset'
    return 'increased' if any(b[k]>a[k] for k in a) else 'unchanged'

ap=argparse.ArgumentParser()
ap.add_argument('case',choices=['smoke','stress','control','single','batch6'])
ap.add_argument('--expected',type=Path,help='Independent 21-file JSON digest manifest')
ap.add_argument('--data',type=Path,help='directory containing s3_nev200')
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--quick',action='store_true',help='two orders of one warm call each')
args=ap.parse_args()
if not __debug__ or np.finfo(np.longdouble).nmant<=52:raise RuntimeError('Assertions and extended precision required')
if platform.machine() != 'x86_64':ap.error('Use native x86-64 Linux for this branch')
supplied=args.case in ('single','batch6')
if supplied:
    if not args.data or not args.expected:ap.error('Both --data and --expected are required')
    verify(args.data,args.expected)
elif args.data or args.expected:ap.error('Generated cases do not accept data paths')
if subprocess.check_output(['rustc','-Vv'],text=True)!=RUSTC: ap.error('Use the pinned Rust compiler in README.md')
if sha('BUILD_SOURCES.sha256')!=BUILD_SOURCES:ap.error('Build identity mismatch')
for manifest_file in ('SHA256SUMS','build/binaries.sha256'):
    subprocess.run(['sha256sum','-c','--quiet',manifest_file],check=True)
engines=['candidate','previous','prior','related','stream','integrated','compensated']
libs={}
for tag,key in [('ob','KB_OPENBLAS'),('mkl','KB_MKL'),('blis','KB_BLIS')]:
    if os.getenv(key):
        if tag=='blis' and os.getenv('KB_BLIS_DIM64')!='1':
            ap.error('Use BLIS only with 64-bit dim_t and LP64 CBLAS. Confirm with KB_BLIS_DIM64=1.')
        path=Path(os.environ[key])
        if not path.is_absolute():ap.error('Use absolute LP64 shared library paths')
        libs[tag]=sha(path)
        engines.extend([tag+'-inner',tag+'-outer'])
if not libs:ap.error('Set KB_OPENBLAS, KB_BLIS or KB_MKL to an installed LP64 shared object')
if os.getenv('LD_PRELOAD'):ap.error('Remove preloaded runtimes for this process')
if 'ob' in libs:
    config = subprocess.check_output([os.sys.executable,'-c',
        'import ctypes,sys; f=ctypes.CDLL(sys.argv[1]).openblas_get_config; f.restype=ctypes.c_char_p; print(f().decode())',
        os.environ['KB_OPENBLAS']],text=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
    if 'USE64BITINT' in config:ap.error('OpenBLAS must have LP64 CBLAS integers')
out=args.out
out.mkdir()
allowed=sorted(os.sched_getaffinity(0))
budget=int(os.getenv('SLURM_CPUS_PER_TASK',len(allowed)))
if budget>len(allowed) or budget<=0:ap.error('Check CPU binding')
topology = 'single pinned CPU'
if budget > 1 or len(allowed)>budget:
    topology = 'sysfs physical siblings'
    paths = {i:Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list') for i in allowed}
    if not all(p.is_file() for p in paths.values()):
        if args.case!='smoke' or not args.quick or len(allowed)!=budget:
            ap.error('Physical topology unavailable. Only a pinned quick smoke is supported.')
        topology = 'unverified logical CPUs, smoke only'
        print(topology)
    cores={}
    for i in allowed:
        siblings=paths[i].read_text() if topology=='sysfs physical siblings' else str(i)
        cores.setdefault(siblings,i)
    if len(cores)<budget:ap.error('Insufficient physical cores')
    os.sched_setaffinity(0,list(cores.values())[:budget])
n={'smoke':160,'control':1300}.get(args.case,800)
nev=n//4 if n==160 else 200
kind='batch6' if args.case=='batch6' else 'single'
data=args.data if args.case in ('single','batch6') else out
root=data/f's3_nev{nev}'
cpu_flags=[set(x.split()) for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('flags')]
if not cpu_flags or not all({'avx2','fma'} <= x for x in cpu_flags):
    ap.error('Use AVX2/FMA CPUs for this kit')
if args.case in ('smoke','stress'):smoke(root,n)
if n==1300:command('previous',['gen','--data',out],out/'generate.log')
if not root.is_dir():raise ValueError('Missing stage 3 files')
def inputs():
    return {p.name:sha(p) for p in sorted(root.glob('*.bin')) if p.name.startswith(('F_','R_','ops_'))}
manifest=inputs()
report=out/'return'
report.mkdir()
meta=dict(case=args.case,topology=topology,n=n,source='supplied, provenance requires review' if supplied else 'generated control',
    affinity=sorted(os.sched_getaffinity(0)),cpu=next((x for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),
    rust=subprocess.check_output(['rustc','-Vv'],text=True),arch=platform.machine(),numpy=np.__version__,libs=libs,inputs=manifest,
    binaries=Path('build/binaries.sha256').read_text(),quick=args.quick,
    baseline='ffa60e196a9d2efe38c03b2bb4c71bb7b79269dd',prior='a2abe3897666962c395d8613ec0f252960e29bbf',
    candidate='e4fd7cb7c4373de41f1414f207da250a876625b3',drafts={'related': ('e65410f7961260b261f4708f6e236c45857116c5', '25ad0a8e87369816d277dde9b5aa79e39bde72c26459585c620c013f24b0ce91'), 'stream': ('a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a', '33185266fb89322b6b28edcaa4622aaf7057609b498b2e653b43010d8e9f6a95')},build_sources=sha('BUILD_SOURCES.sha256'),scipy_lp64=False,source_manifest=sha('SHA256SUMS'))
meta['source_ids']=SOURCE_IDS
meta['integrated']=INTEGRATED
if supplied:meta['provider_manifest']=sha(args.expected)
(report/'metadata.json').write_text(json.dumps(meta,indent=2))
samples=[]
for rep in range(2 if args.quick else 4):
    for pos,engine in enumerate(np.roll(engines,rep//2)[::(-1)**rep]):
        dest=out/f'{rep}.{engine}.bin'
        log=report/f'{rep}.{engine}.log'
        flavor='bismuth' if engine in SOURCE_IDS else engine
        before=telemetry()
        elapsed=command(engine,['tables','--engine',flavor,'--kind',kind,'--data',data,'--nev',nev,'--n',n,'--round',rep,
                                '--reps',1 if args.quick else 5,'--capture',dest],log)
        after=telemetry()
        text=log.read_text()
        for key in ('KB_OPENBLAS','KB_MKL','KB_BLIS'):
            if os.environ.get(key):text=text.replace(os.environ[key],Path(os.environ[key]).name)
        log.write_text(text)
        if not re.search(rf"\b(?:pool|worker)_threads={budget}\b",text): raise RuntimeError('CPU count mismatch')
        samples.append((rep,pos,engine,dest,elapsed,assess(before,after),re.search('median_ms=([0-9.]+)',text)[1],re.search('vmhwm_mib=([0-9.]+)',text)[1]))
        with (report/'telemetry.jsonl').open('a') as f:print(json.dumps([rep,pos,str(engine),before,after]),file=f)
profile=out/'profile.bin'
command('profile',['tables','--engine','bismuth','--kind',kind,'--data',data,'--nev',nev,'--n',n,'--reps',1,'--capture',profile],report/'instrumented.log')
assert manifest==inputs()
expected=np.stack(list(audit(root,n,kind)))
assert np.isfinite(expected).all()
reference=out/'reference.csv'
fmt=lambda x:np.format_float_scientific(x,precision=36,unique=False,trim='k')
with reference.open('x') as f:
    print('real,imag',file=f)
    for z in expected.ravel():
        print(fmt(z.real)+','+fmt(z.imag),file=f)
meta['reference_sha256']=sha(reference)
(report/'metadata.json').write_text(json.dumps(meta,indent=2))
old=sha(out/'0.previous.bin')
assert sha(profile)==old
failed=False
with (report/'results.csv').open('x') as f:
    w=csv.writer(f)
    w.writerow('round,position,engine,process_sec,throttle,median_ms,peak_mib,table,entries,max_abs,max_rel,worst,count_gt_1e-12,bad_indices,output_sha256'.split(','))
    for rep,pos,engine,dest,wall,throttle,ms,peak in samples:
        digest=sha(dest)
        if engine in ('candidate','previous','prior') and digest!=old: raise RuntimeError('Outputs differ between builds or passes')
        if engine in ('related','stream','integrated') and digest!=sha(out/'0.related.bin'):
            print('Different bytes vs related for',engine,'review before acceptance')
            failed=True
        if digest!=sha(out/f'0.{engine}.bin'):
            print(f'Unstable output between processes for {engine}. Exclude it and review the logs.')
            failed=True
        result=np.fromfile(dest,'<c16').reshape(expected.shape)
        assert np.isfinite(result).all()
        for i,(got,want) in enumerate(zip(result,expected)):
            absolute=abs(got-want)
            relative=np.divide(absolute,abs(want),out=np.where(absolute==0,0.,np.inf).astype(np.longdouble),where=abs(want)!=0)
            np.savetxt(report/f'{rep}.{engine}.{i}.errors.csv',np.column_stack([absolute,relative]),delimiter=',',header='absolute,relative',comments='')
            bad=np.flatnonzero(relative>1e-12)
            failed |= bool(len(bad))
            w.writerow([rep,pos,engine,wall,throttle,ms,peak,i,441,max(absolute),max(relative),int(relative.argmax()),len(bad),'+'.join(map(str,bad)),digest])
assert manifest==inputs()
if supplied:
    verify(args.data,args.expected)
    if sha(args.expected)!=meta['provider_manifest']:raise ValueError('Provider manifest changed')
for tag,key in [('ob','KB_OPENBLAS'),('mkl','KB_MKL'),('blis','KB_BLIS')]:
    if tag in libs and sha(os.environ[key])!=libs[tag]: raise RuntimeError('Runtime changed during run')
if any(r[5]!='unchanged' for r in samples):
    print('Thermal counters missing or changed. Review telemetry before using times. No automatic hardware acceptance.')
print('Review',report,'for input provenance, strict errors, thermal controls and timings.')
if failed:raise SystemExit('Strict checks failed. Retain the logs. Exclude failing engines from rankings.')
