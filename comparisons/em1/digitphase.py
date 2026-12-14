"""Instrument the compact path only in a copy used for attribution."""
from pathlib import Path
import shutil
import csv
import subprocess
import sys
import re

base = Path('phase6')
shutil.copytree('../digit/src',base/'src')
p = base/'src/complex.rs'
s = p.read_text()
a = s.index('fn meson_compact(')
b = s.index('#[test]',a)
part = s[a:b]
for mark,tag in [('    grow_meson(', 'start'),('    if !meson_fast(', 'allocate'),
                 ('    let (u, w)', 'operators'),('    verify_cancelled(', 'trace')]:
    assert part.count(mark)==1
    part = part.replace(mark, f'    let {tag} = std::time::Instant::now();\n'+mark)
assert part.count('    true\n}')==1
part = part.replace('    true\n}', '''    let end = std::time::Instant::now();
    eprintln!("PHASE {:?} {:?} {:?} {:?}", (allocate-start).as_nanos(),
        (operators-allocate).as_nanos(), (trace-operators).as_nanos(), (end-trace).as_nanos());
    true
}''')
p.write_text(s[:a]+part+s[b:])
args = ['taskset','-c','6','rustc','--edition','2021','-O','-C','codegen-units=1','-C','llvm-args=-align-all-functions=6']
subprocess.run(args+['--crate-name','bismuth','--crate-type','rlib',base/'src/lib.rs','-o',base/'libbismuth.rlib'],check=True)
subprocess.run(args+['--extern','bismuth=phase6/libbismuth.rlib','bench_openblas.rs','-o',base/'bench_openblas'],check=True)
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['case','round','warmup','table','scratch_ns','operators_ns','trace_ns','verify_ns'])
jobs = [('perturbed','primary'),('751388','batch'),('control','control')]
for num in range(2):
    for case,mode in jobs[::1-2*num]:
        n = 1300 if mode=='control' else 800
        batch = mode=='batch'
        dest = base/f'{case}.{num}.bin'
        with dest.with_suffix('.log').open('x') as out:
            subprocess.run(['taskset','-c','1-4',base/'bench_openblas','tables','--engine','bismuth',
                '--kind','batch6' if batch else 'single','--data',case,'--n',str(n),'--nev','200',
                '--reps','1','--capture',dest],check=True,stdout=out,stderr=subprocess.STDOUT)
        assert dest.read_bytes()==Path(f'digit-{mode}/{case}.0.dig6.bin').read_bytes()
        log = dest.with_suffix('.log').read_text()
        assert 'pool_threads=4' in log
        vals = re.findall(r'^PHASE (\d+) (\d+) (\d+) (\d+)$',log,re.M)
        size = 6 if batch else 1
        assert len(vals)==2*size,(case,len(vals))
        for i,v in enumerate(vals):
            writer.writerow([case,num,int(i<size),i%size,*v])
        sys.stdout.flush()
