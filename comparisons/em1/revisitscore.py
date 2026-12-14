"""Preserve seven samples per process. Check against the independent fresh oracle."""
import csv, re, hashlib, sys, statistics
from pathlib import Path
from finalscore import load,errors
import numpy as np
samples=sorted(Path('revisit-results').glob('*.bin'))
assert len(samples)==18
expected=load('910075',0)
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['case','order','engine','median_ms','peak_mib','max_rel','sha256']+['ms'+str(i) for i in range(7)])
for p in samples:
    case,seq,tag,_=p.name.split('.')
    log=p.with_suffix('.log').read_text()
    assert 'pool_threads=4' in log
    t=list(map(float,re.search(r'samples=\[([^\]]+)\]',log)[1].split(',')))
    ms=re.search('median_ms=([0-9.]+)',log)[1]
    assert len(t)==7 and statistics.median(t)==float(ms)
    raw=p.read_bytes()
    assert raw==Path('fresh-results/910075.0.original.bin').read_bytes()
    e=errors(np.frombuffer(raw,'<c16'),expected)
    assert e[3]==0
    writer.writerow([case,seq,tag,ms,re.search('vmhwm_mib=([0-9.]+)',log)[1],e[1],hashlib.sha256(raw).hexdigest(),*t])
