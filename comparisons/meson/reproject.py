"""Diagnostic only. Compare two compensation schedules on the same flagged entries."""
import ast
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from full_reference import materialize

root, refs = map(Path,sys.argv[1:3])
variant = sys.argv[3] if len(sys.argv)>3 else "lanes"
assert variant in ("lanes","interleaved")
print('seed,index,pass,slot,tag,iteration,ms,scratch_bytes,peak_kib,extra_ms,original_re,original_im,corrected_re,corrected_im,ref_re,ref_im,before_relative,after_relative')
for seed, source, index in [(378751,378751,14),(751388,751388,376),(751392,751388,288)]:
    re,im = np.loadtxt(refs/f'{seed}.ref',dtype=np.longdouble,delimiter=',').T
    want = (re+1j*im)[index]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'input'
        materialize(path,seed,source)
        first = None
        for rd in range(4):
            for slot,tag in enumerate(['serial',variant][::(-1)**rd]):
                result = Path(d)/f'{rd}-{tag}'
                cmd = ['taskset','-c','1-4',root/tag/'bench_openblas','800','1',result,path,str(index)]
                p = subprocess.run(cmd,text=True,capture_output=True,check=True)
                rows = list(csv.reader(p.stdout.splitlines()[1:]))
                assert len(rows)==len(p.stderr.splitlines())==2
                for row,line in zip(rows,p.stderr.splitlines()):
                    i,extra,old,new = ast.literal_eval(line)
                    assert i==index
                    errors = [abs(complex(*v)-want)/abs(want) for v in (old,new)]
                    print(seed,index,rd,slot,tag,*row[1:],extra,*old,*new,re[index],im[index],
                          *errors,sep=',',flush=True)
                if first is None:
                    first = result.read_bytes()
                assert first==result.read_bytes()
