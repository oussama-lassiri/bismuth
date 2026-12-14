"""Re-serialize synthetic fixtures in the native harness order, undoing source_form on disk."""
from pathlib import Path
import numpy as np
from input import write
import tempfile
import sys
n, h = 800,400
root = Path(sys.argv[1])
def make(seed,batch):
    dst=root/str(seed)/'s3_nev200'
    dst.mkdir(parents=True)
    for k in range(6 if batch else 1):
        with tempfile.TemporaryDirectory() as d:
            raw=Path(d)/'profile'
            write(raw,n,seed+k,'profile')
            with raw.open('rb') as f:
                suffix=f'b{k}' if batch else 'single'
                for x in ('F','R'):
                    np.fromfile(f,'<c16',n*n).tofile(dst/f'{x}_{suffix}.bin')
                b=np.fromfile(f,'<c16',28*h*h).reshape(2,14,h,h)
                w=np.fromfile(f,'<f8',14*n).reshape(2,7,n)
                assert not f.read(1)
        for side in range(2 if k==0 else 1):
            t=16 if side else 19+k if batch else 24
            block=np.roll(b[side],7,axis=0)
            (block.conj().transpose(0,2,1) if side else block).tofile(dst/f'ops_t{t}_h.bin')
            (np.roll(w[side],h,axis=1) if side else w[side]).tofile(dst/f'ops_t{t}_diag.bin')
make(378751,False)
make(607321,False)
make(751388,True)
