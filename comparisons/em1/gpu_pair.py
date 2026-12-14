"""Private on-node comparisons, one cell per launch. No scheduling or changes to host settings."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from gpucheck import matrices, require

def digest(file):
    with open(file,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def plan(bc):
    return [16,24] if bc=='per' else [16]

def telemetry():
    data={'time':time.time(),'load':os.getloadavg(),'throttle':{}}
    for path in Path('/sys/devices/system/cpu').glob('cpu*/thermal_throttle/*throttle_count'):
        try: data['throttle'][str(path)]=int(path.read_text())
        except (ValueError,OSError):pass
    if shutil.which('nvidia-smi'):
        r=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
        data['gpu']=r.stdout.strip() if r.returncode==0 else 'unavailable'
    return data

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('boundary',choices=['per','opn'])
    parser.add_argument('mass',choices=['charm','light'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--fields',type=Path,default=Path('fields'))
    parser.add_argument('--libs',type=Path,default=Path('native'))
    parser.add_argument('--runner',type=Path,default=Path('original/table/bench_openblas'))
    parser.add_argument('--execute',action='store_true')
    a=parser.parse_args()
    bc,q=a.boundary,a.mass
    sources=plan(bc)
    field=a.fields/('Em1Per_n1' if bc=='per' else 'Em1Opn_n1')
    expected={'per':'1a0286f297d18a2c30444d75b31296c5f7f8b7a6c05f8fe5bf239c061ef8cb84',
              'opn':'7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515'}[bc]
    require(digest(field)==expected,'wrong gauge bytes')
    require(a.runner.name=='bench_openblas' and a.runner.is_file(),'missing bench_openblas')
    order=['audit_base','audit_group','original','group_trial','group_trial','original']
    need=6*len(sources)*48*800*800*16
    print('one GPU, CPU affinity',sorted(os.sched_getaffinity(0)),'order',order,'raw bytes',need)
    if not a.execute:
        print('Plan only. Review exclusive allocation, space, site policy, cooling and library linkage.')
        return
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','')
    require(bool(devices) and devices!='-1' and ',' not in devices,'allocate exactly one visible GPU')
    require(shutil.disk_usage(a.out.parent).free>need+(1<<30),'insufficient output space')
    libraries={k:(a.libs/k/'libdirac_gpu.so').resolve(strict=True) for k in set(order)}
    hashes={k:digest(f) for k,f in libraries.items()}
    require(len(set(hashes.values()))==4,'need distinct audited and timed libraries')
    a.out.mkdir()
    meta={'fields':expected,'runner':digest(a.runner),'libraries':hashes,'bc':bc,'mass':q,
          'sources':sources,'cpus':sorted(os.sched_getaffinity(0)),'order':order}
    (a.out/'inputs.json').write_text(json.dumps(meta,indent=2))
    dirs=[]
    for i,tag in enumerate(order):
        d=a.out/f'{i}-{tag}'
        d.mkdir()
        dirs.append(d)
        env=dict(os.environ,KB_GPU_DIR=str(libraries[tag].parent))
        require(digest(libraries[tag])==hashes[tag] and digest(a.runner)==meta['runner'],'binary changed')
        cmd=[str(a.runner.resolve()),'gpu','--bc',bc,'--quark',q,'--ts',','.join(map(str,sources)),
             '--nev','200','--cnfg',str(a.fields),'--data',str(d)]
        before=telemetry()
        start=time.monotonic()
        with (d/('audit.log' if i<2 else 'timed.log')).open('x') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-start
        (d/'run.json').write_text(json.dumps({'before':before,'after':telemetry(),
            'wall_s':elapsed,'returncode':result.returncode},indent=2))
        result.check_returncode()
        if i==1:
            subprocess.run([sys.executable,str(Path(__file__).with_name('gpucheck.py')),bc,q,*dirs],check=True)
        if i>=2:
            for t in sources:
                f=f'tau_{bc}_{q}_nev200_t{t}.bin'
                print(i,f,matrices(dirs[0]/f,d/f),flush=True)
        require(digest(field)==expected,'gauge changed')
    print('Raw runs complete. Check placement, temperature, throttling and noise before timing claims.')

if __name__=='__main__':main()
