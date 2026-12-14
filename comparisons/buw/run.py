"""BUW one-node benchmark. Run with Slurm, or explicitly opt in on a non-cluster test host."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess as sp
import sys
import tempfile
import zipfile
from build import build, FLAGS, LIBS, sha
from report import summarize

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mode',choices=['smoke','full','supplied'],default='smoke')
parser.add_argument('--data',type=Path)
parser.add_argument('--suites',nargs='+',choices=['projection','table','batch','large'])
parser.add_argument('--vendors',nargs='+',choices=list(LIBS),default=['openblas'])
parser.add_argument('--threads',nargs='+',type=int)
parser.add_argument('--passes',type=int,default=4)
parser.add_argument('--seed',type=int)
parser.add_argument('--local',action='store_true',help='dedicated non-cluster test machine only')
args = parser.parse_args()
os.umask(0o077)
if (args.mode=='supplied') != bool(args.data):
    parser.error('supplied mode needs --data and only that mode accepts files')
if not args.local and not (os.getenv('SLURM_JOB_ID') and os.getenv('SLURM_STEP_ID')):
    parser.error('run through srun inside an allocation')
if args.local and os.getenv('SLURM_JOB_ID'):
    parser.error('omit --local inside Slurm')
if args.data and (args.seed is not None or not args.data.is_dir()):
    parser.error('supplied runs need a directory and no synthetic seed')
if sys.byteorder!='little' or not sys.platform.startswith('linux') or not __debug__:
    parser.error('use Linux little endian, Python without -O')
if args.passes<4 or args.passes%2 or len(set(args.vendors))!=len(args.vendors):
    parser.error('use distinct vendors and an even pass count >= 4')
if os.getenv('LD_PRELOAD') or os.getenv('MKL_DOMAIN_NUM_THREADS'):
    parser.error('incompatible preload or MKL thread override')
for key in list(os.environ):
    if key in ('OMP_PLACES','OMP_PROC_BIND','GOMP_CPU_AFFINITY','KMP_AFFINITY') or key.endswith('_NT') and key.startswith('BLIS_'):
        del os.environ[key]
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',
                  MKL_INTERFACE_LAYER='LP64',MKL_THREADING_LAYER='GNU', MKL_DYNAMIC='FALSE')
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected,name = line.split('  ',1)
    if sha(root/name)!=expected:
        raise ValueError('source checksum mismatch: '+name)
import numpy as np
from cases import projection, table
from measure import HEADER, trials
if np.finfo(np.longdouble).nmant<=52:
    parser.error('extended precision not available')
allowed = sorted(os.sched_getaffinity(0))
physical = {}
for cpu in allowed:
    syscpu = Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
    siblings = str(cpu) if args.local and not syscpu.exists() else (syscpu/"thread_siblings_list").read_text().strip()
    physical.setdefault(siblings,cpu)
cpus = sorted(physical.values())
budget = min(len(cpus),int(os.environ.get('SLURM_CPUS_PER_TASK',len(cpus))))
threads = sorted(set(args.threads or [1,min(4,budget)]))
if not budget or min(threads)<1 or max(threads)>budget:
    parser.error('requested threads exceed distinct cores allocated')
smoke = args.mode=='smoke'
suites = args.suites or (['projection','table','batch'] if smoke else ['projection','table'])
if len(set(suites))!=len(suites) or (smoke and 'large' in suites):
    parser.error('use distinct suites, large requires full or supplied mode')
info = Path('/proc/cpuinfo').read_text().splitlines()
meta = dict(topology="siblings" if syscpu.exists() else "logical only",mode=args.mode,slurm=not args.local,cpu=next((x.split(':',1)[1].strip() for x in info if x.startswith('model name')),'unknown'),
            arch=platform.machine(),kernel=platform.release(),cpus=cpus[:budget],threads=threads,suites=suites,
            passes=args.passes,seed=args.seed,python=platform.python_version(),numpy=np.__version__,flags=FLAGS,
            rustc=sp.check_output(['rustc','-Vv'],text=True),source_manifest=sha(root/'SHA256SUMS'),
            start_load=os.getloadavg(),precision=np.finfo(np.longdouble).nmant)
with tempfile.TemporaryDirectory(prefix='bismuth-') as tmp:
    work = Path(tmp)
    print('Building isolated binaries for',args.vendors,flush=True)
    meta['builds'] = build(root,work,args.vendors,sorted(set('table' if s=='large' else s for s in suites)))
    engines = ['candidate',*args.vendors,'previous']
    raw = work/'raw.csv'
    with raw.open('x',buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for suite in suites:
            seed = args.seed if args.seed is not None else dict(projection=624179,table=607321,batch=751388,large=93771)[suite]
            meta.setdefault('seeds',{})[suite] = None if args.data else seed
            jobs = projection(work,smoke,args.data,seed) if suite=='projection' else table(work,smoke,args.data,seed,suite=='batch',suite=='large')
            for job in jobs:
                for t in threads:
                    trials(writer,work,engines,'table' if suite=='large' else suite,job,cpus[:t],args.passes)
    meta['end_load'] = os.getloadavg()
    summarize(raw,work/'summary.csv',engines,args.passes)
    (work/'run.json').write_text(json.dumps(meta,indent=2,default=int)+'\n')
    output = Path.cwd()/('bismuth-'+args.mode+'-'+os.urandom(5).hex()+'.zip')
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('run.json','raw.csv','summary.csv'):
            z.write(work/name,name)
    print('Review summary.csv for failures. Results:',output.name)
