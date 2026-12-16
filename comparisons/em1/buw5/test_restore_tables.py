"""Offline round-trip, sign, layout, missing-input and provenance checks."""
from pathlib import Path
import tempfile
import numpy as np
from restore_tables import stage
from verify_input import verify
from site_check import errors
import json


def test(n):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        banks=root/'banks'
        banks.mkdir()
        src=root/'minimal'
        src.mkdir()
        size=16*n*n
        for t in (16,19,20,21,22,23,24):
            for part,count in [('diag',7*n),('h',28*(n//2)**2)]:
                np.full(count, t, dtype='<f8').tofile(banks/f'ops_t{t}_{part}.bin')
        for t in (16,24):
            with (root/f'tau_per_charm_nev200_t{t}.bin').open('xb') as f:
                f.truncate(48*size)
                for k in (range(19,25) if t==16 else [16]):
                    a=np.arange(n*n*2,dtype='<f8').reshape(n,n,2)
                    a+=k
                    a[0,0]=[-0.,0.]
                    a[0,-1]=[0.,-0.]
                    f.seek(k*size)
                    f.write(a.tobytes())
                    a.tofile(src/(f'F_b{k-19}.bin' if t==16 else 'R_single.bin'))
        a=stage(root,banks,root/'a',True,n=n)
        b=stage(src,banks,root/'b',False,a['supplied'],n)
        assert not a['matched_manifest'] and b['matched_manifest']
        assert len(a['supplied'])==21 and len(a['outputs'])==28
        assert a['outputs']==b['outputs'] and not b['reverse_equals_reconstruction']
        d=root/'b'/f's3_nev{n//4}'
        assert (d/'R_single.bin').read_bytes()==(src/'R_single.bin').read_bytes()
        assert (d/'F_single.bin').read_bytes()==(src/'F_b5.bin').read_bytes()
        for i in range(6):
            f=np.fromfile(src/f'F_b{i}.bin','<f8').reshape(n,n,2)
            v=np.indices((n,n))
            sign=np.where((v[0]<n//2)==(v[1]<n//2),1.,-1.)
            expected=np.stack([f[:,:,0].T*sign,f[:,:,1].T*(-sign)],axis=-1).astype('<f8')
            assert expected.tobytes()==(d/f'R_b{i}.bin').read_bytes()
        hashes=root/'expected.json'
        hashes.write_text(json.dumps(a['supplied']))
        assert verify(root/'b',hashes,n)==b['outputs']
        if n>8:return
        raw=d/'R_b4.bin'
        v=raw.read_bytes()
        raw.write_bytes(bytes([v[0]^1])+v[1:])
        try: verify(root/'b',hashes,n)
        except ValueError: pass
        else: raise AssertionError('modified reverse accepted')
        raw.write_bytes(v)
        hashes.write_text('{"F_b0.bin":"x","F_b0.bin":"y"}')
        try: verify(root/'b',hashes,n)
        except ValueError: pass
        else: raise AssertionError('duplicate key accepted')
        e=errors(np.array([0j,1j,3+4j]),np.array([0j,0j,3+4j]))
        assert e[0]==0 and e[2]==0 and np.isinf(e[1])
        def fail(expected=None,dest='bad'):
            try:stage(src,banks,root/dest,False,expected,n)
            except (ValueError,FileNotFoundError,FileExistsError):pass
            else:raise AssertionError('bad input accepted')
            if dest=='bad':assert not (root/dest).exists()
        fail({})
        fail(dict(a['supplied'],**{'F_b4.bin':'a'*64}))
        fail(dest='b')
        (src/'R_b5.bin').write_bytes(bytes(size))
        fail()
        (src/'R_b5.bin').unlink()
        (src/'F_single.bin').write_bytes(bytes(size))
        fail()
        (src/'F_single.bin').unlink()
        (src/'R_single.bin').write_bytes(bytes(size-1))
        fail()
        np.full(n*n*2,np.nan,dtype='<f8').tofile(src/'R_single.bin')
        fail()
        (src/'R_single.bin').unlink()
        fail()


if __name__=='__main__':
    test(8)
    test(800)
    print('eight refusals at n=8, both layouts and all 6 reconstructed blocks passed at n=8 and 800')
