from pathlib import Path
import tempfile
import numpy as np
from reference import reference
src=Path('control/s3_nev200')
n,h=1300,650
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'control'
    with p.open('wb') as out:
        for x in ('F','R'):
            np.fromfile(src/f'{x}_gen1300.bin','<c16').tofile(out)
        for tag in ('gA','gB'):
            a=np.fromfile(src/f'ops_{tag}_h.bin','<c16').reshape(14,h,h)
            if tag=='gB': a=a.conj().transpose(0,2,1)
            np.roll(a,7,axis=0).tofile(out)
        for tag in ('gA','gB'):
            a=np.fromfile(src/f'ops_{tag}_diag.bin','<f8').reshape(7,n)
            (np.roll(a,h,axis=1) if tag=='gB' else a).tofile(out)
    with open('control.ref','w') as f:
        for x in reference(p,n,range(441)): print(x.real,x.imag,sep=',',file=f)
