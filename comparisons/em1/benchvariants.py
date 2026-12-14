"""Summarize fresh-process ablations whose outputs must match the pinned original."""
from pathlib import Path
import csv,hashlib,sys,re
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,pass,engine,ms,peak_mib,output_sha256'.split(','))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p in sorted(Path('compare-radix').glob('*.bin')):
    name,order,engine,_=p.name.split('.')
    ref='matched/control.0.original.bin' if name=='control' else f'stress/{name}.0.profile.bin'
    assert sha(p)==sha(ref)
    log=p.with_suffix('.log').read_text()
    def value(key):
        return re.findall(r'\b'+key+r'=([\d.]+)',log)[-1]
    w.writerow([name,order,engine,value('median_ms'),value('vmhwm_mib'),sha(p)])
