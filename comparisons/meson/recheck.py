"""Checked comparison of the unchanged table route after projection dispatch changes."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from input import write


root = Path(sys.argv[1]).resolve()
dest = root/sys.argv[2]
dest.mkdir()
env = dict(os.environ, OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', OMP_NUM_THREADS='4',
           MKL_THREADING_LAYER='GNU', MKL_INTERFACE_LAYER='LP64', MKL_DYNAMIC='FALSE')
with (dest/'raw.csv').open('x', buffering=1) as log:
    print('case,n,seed,threads,pass,slot,engine,iteration,ms,scratch_bytes,peak_kib,sha256',file=log)
    for case,n,seed in [('profile',800,607321),('batch',800,751388),('random',1300,93771)]:
        p = dest/f'{case}-{n}-{seed}-4'
        p.mkdir()
        batch = case == 'batch'
        folder = root/'batch' if batch else root
        inputs = [p/f'in.{i}' for i in range(6)] if batch else [p/'in']
        for i,path in enumerate(inputs):
            write(path,n,seed+i,'profile' if batch else case)
        previous = {}
        for rd in range(4):
            order = np.roll(['candidate','ob','proof','mkl'],rd//2)[::(-1)**rd]
            for slot,tag in enumerate(order):
                target = p/f'{tag}.{rd}'
                cmd = ['taskset','-c','1-4',folder/tag/'bench_openblas',str(n),'1',target,p/'in']
                rows = subprocess.check_output(cmd,env=env,text=True)
                data = target.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                for row in csv.reader(rows.splitlines()[1:]):
                    print(case,n,seed,4,rd,slot,tag,*row[1:],digest,sep=',',file=log)
                a = np.frombuffer(data,'<c16')
                assert len(a)==441*len(inputs) and np.isfinite(a).all()
                assert previous.setdefault(tag,digest)==digest
            assert previous['proof']==previous['candidate']
        for path in inputs:
            path.unlink()
