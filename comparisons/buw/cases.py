"""Generate shared inputs or use explicitly supplied column-major little-endian arrays."""
from pathlib import Path
import shutil
import gc
import sys
import numpy as np
from build import sha
sys.path.insert(0,str(Path(__file__).resolve().parent/'comparisons/meson'))
from input import write
from reference import reference


def checked(path, size):
    if path.stat().st_size != size:
        raise ValueError(f'wrong input length for {path.name}, expected {size} bytes')
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            if not np.isfinite(np.frombuffer(buf,dtype='<f8')).all():
                raise ValueError('nonfinite input')
    return sha(path)


def projection(folder, smoke, data, seed):
    m,k,cols = (32,2049,4) if smoke else (200,41472,64)
    path = folder/'projection.bin'
    if data:
        source = data/path.name
        if source.stat().st_size==16*k*(m+4):
            cols = 4
        if source.stat().st_size!=16*k*(m+cols):
            raise ValueError('expected a basis and either 4 or 64 solution columns')
        shutil.copyfile(source,path)
    else:
        rng = np.random.default_rng(seed)
        a = np.empty((m,k),dtype='<c16')
        phase = rng.uniform(-np.pi,np.pi,k)
        for row,freq in zip(a,rng.choice(k,m,replace=False)):
            row[:] = np.exp(1j*(phase+(2*np.pi/k)*(freq*np.arange(k)%k)))/np.sqrt(k)
        b = (rng.normal(size=(cols,k))+1j*rng.normal(size=(cols,k))).astype('<c16')
        with path.open('xb') as f:
            a.tofile(f)
            b.tofile(f)
    digest = checked(path,16*k*(m+cols))
    z = np.fromfile(path,'<c16').reshape(m+cols,k).astype(np.clongdouble)
    want = np.einsum('mk,nk->nm',z[:m].conj(),z[m:])
    for n in ([4] if cols==4 else [4,64]):
        yield f'projection-{m}x{n}x{k}', [str(n),path], [str(m),str(k)], want[:n].ravel(), [digest]


def table(folder, smoke, data, seed, batch, large):
    n = 36 if smoke else (1300 if large else 800)
    count = 6 if batch else 1
    case = 'batch' if batch else 'table'
    name = f'{case}-{n}'
    stem = folder/name
    inputs = [Path(str(stem)+f'.{i}') for i in range(count)] if batch else [stem]
    digests, values = [], []
    for i,path in enumerate(inputs):
        if data:
            source = data/path.name
            if source.stat().st_size!=16*9*n*n+14*n*8:
                raise ValueError(f'wrong input length for {path.name}')
            shutil.copyfile(source,path)
        else:
            write(path,n,seed+i,'random' if large else 'profile')
        digests.append(checked(path,16*9*n*n+14*n*8))
        ref = path
        if i:
            # The batch adapter uses the first source bank for every sink.
            ref = folder/f'reference-{i}'
            shutil.copyfile(path,ref)
            block = n*n//4*16
            with ref.open('r+b') as dst, inputs[0].open('rb') as first:
                for start,size in [(2*n*n*16+14*block,14*block),(2*n*n*16+28*block+7*n*8,7*n*8)]:
                    first.seek(start)
                    dst.seek(start)
                    dst.write(first.read(size))
        print(f'Checking all entries for {name} ({i+1}/{count})',flush=True)
        values.append(reference(ref,n,range(441)))
        gc.collect()
        if i:
            ref.unlink()
    yield name, [str(n),'3'], [stem], np.concatenate(values), digests
