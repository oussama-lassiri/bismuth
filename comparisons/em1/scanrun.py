"""Paired fresh-process timing. Every output byte must match the validated panel run."""
from pathlib import Path
import subprocess, hashlib, csv, sys
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('slice,width,order,engine,first_ms,warm1_ms,warm2_ms,warm3_ms,peak_kib,sha256'.split(','))
out=Path('scans')
out.mkdir()
for t in (24,16):
    for n in (1,5,4,8,2,7,3,6):
        for rep in range(4):
            for e in ['scan','final'][::(-1)**rep]:
                dst=out/f'{t}.{n}.{rep}.{e}'
                args=['taskset','-c','5-6',f'{e}/width/bench_openblas',str(n),f'widths/{t}.in',dst]
                lines=subprocess.check_output(args,text=True).splitlines()
                assert len(lines)==4
                raw=dst.read_bytes()
                assert raw==Path(f'widths/{t}.{n}.0.original').read_bytes()
                w.writerow([t,n,rep,e,*[row.split(',')[1] for row in lines],lines[-1].split(',')[2],hashlib.sha256(raw).hexdigest()])
                sys.stdout.flush()
