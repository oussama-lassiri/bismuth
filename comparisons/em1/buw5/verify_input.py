"""Recompute the archived input contract before and after timing."""
import hashlib
import json
import sys
from pathlib import Path
from restore_tables import read, gamma5


def unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate manifest key")
    return result


def verify(root, expected, n=800):
    provider = json.loads(expected.read_text(), object_pairs_hook=unique)
    record = json.loads((root/'staging.json').read_text(), object_pairs_hook=unique)
    if record['archive'] != 'a62b6a01031b18a9c609d12f0bdd1cf24fcd830a':
        raise ValueError('Wrong archive')
    if not record['matched_manifest'] or record['supplied'] != provider:
        raise ValueError('Stage with the independent 21-file manifest')
    d = root/f's3_nev{n//4}'
    size = 16*n*n
    sizes = {f'F_b{i}.bin': size for i in range(6)}
    sizes['R_single.bin'] = size
    for t in (16,19,20,21,22,23,24):
        sizes[f'ops_t{t}_h.bin'] = 14*(n//2)**2*16
        sizes[f'ops_t{t}_diag.bin'] = 7*n*8
    if set(provider) != set(sizes):
        raise ValueError('Need seven blocks and fourteen banks')
    actual = {}
    for name,length in sizes.items():
        actual[name] = hashlib.sha256(read(d/name,length)).hexdigest()
    if actual != provider:
        raise ValueError('Original bytes differ from provider manifest')
    for i in range(6):
        forward = read(d/f'F_b{i}.bin',size)
        name = f'R_b{i}.bin'
        reverse = read(d/name,size)
        if reverse != gamma5(forward,n):
            raise ValueError(f'Incorrect gamma5 reverse {i}')
        actual[name] = hashlib.sha256(reverse).hexdigest()
    if read(d/'F_single.bin',size) != forward:
        raise ValueError('Single forward differs from final batch forward')
    actual['F_single.bin'] = actual['F_b5.bin']
    if actual['R_single.bin'] == actual['R_b5.bin']:
        raise ValueError('Single reverse equals reconstruction. Independently confirm the second solve.')
    if actual != record['outputs'] or {p.name for p in d.glob('*.bin')} != set(actual):
        raise ValueError('Unexpected or changed staged files')
    return actual


if __name__ == '__main__':
    verify(*map(Path,sys.argv[1:]))
    print('All bytes and derived layouts checked. Review origin and solver settings separately.')
