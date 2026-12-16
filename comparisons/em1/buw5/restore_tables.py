"""Offline staging for the archived 800 by 800 CPU table layout. No network.

Inputs are read-only. Choose --blocks with F_b0.bin through F_b5.bin plus
R_single.bin, or --tau with the complete periodic charm t16 and t24 files.
--operators names the directory with the fourteen ops_t*.bin files.
--expected accepts an independently supplied JSON object mapping input block
and operator basenames to SHA-256. A digest match alone cannot prove origin.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


def gamma5(raw, n):
    # Work in the serialized column order. Toggle the binary64 sign
    # directly, preserving the original Rust convention for signed zero.
    words = np.frombuffer(raw, '<u8').reshape(n, n, 2).transpose(1, 0, 2).copy()
    top = np.arange(n) < n // 2
    different = top[:, None] != top
    words[:, :, 0] ^= different.astype('<u8') << 63
    words[:, :, 1] ^= (~different).astype('<u8') << 63
    return words.tobytes()


def read(path, size, t=None):
    if path.stat().st_size != size * (48 if t is not None else 1):
        raise ValueError(f'wrong length for {path.name}')
    with path.open('rb') as f:
        if t is not None:
            f.seek(t * size)
        data = f.read(size)
    if len(data) != size or not np.isfinite(np.frombuffer(data, '<f8')).all():
        raise ValueError(f'short or nonfinite data in {path.name}')
    return data


def stage(src, operators, dest, tau, expected=None, n=800):
    if n <= 0 or n % 4:
        raise ValueError('invalid spin dimension')
    if dest.exists():
        raise FileExistsError(dest)
    size = 16 * n * n
    hashes, inputs = {}, {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        target = Path(temp) / f's3_nev{n//4}'
        target.mkdir()

        def save(name, data, supplied=True):
            digest = hashlib.sha256(data).hexdigest()
            hashes[name] = digest
            if supplied:
                inputs[name] = digest
            elif not tau and (src/name).exists() and read(src/name, size) != data:
                raise ValueError(f'inconsistent redundant block {name}')
            with (target/name).open('xb') as f:
                f.write(data)

        for i in range(6):
            name = f'F_b{i}.bin'
            f = (read(src / 'tau_per_charm_nev200_t16.bin', size, 19+i)
                 if tau else read(src / name, size))
            save(name, f)
            save(f'R_b{i}.bin', gamma5(f, n), False)
        save('F_single.bin', f, False)  # Final batch sink is t24.
        r = (read(src / 'tau_per_charm_nev200_t24.bin', size, 16)
             if tau else read(src / 'R_single.bin', size))
        save('R_single.bin', r)
        for t in (16, 19, 20, 21, 22, 23, 24):
            for part, count in [('diag', 7*n), ('h', 28*(n//2)**2)]:
                name = f'ops_t{t}_{part}.bin'
                save(name, read(operators/name, count*8))
        if expected is not None and expected != inputs:
            raise ValueError('supplied manifest must match all seven blocks and fourteen operators')
        meta = dict(archive='a62b6a01031b18a9c609d12f0bdd1cf24fcd830a',
                    source='tau slices' if tau else 'blocks', supplied=inputs,
                    outputs=hashes, matched_manifest=expected is not None,
                    reverse_equals_reconstruction=r == gamma5(f, n),
                    provenance='unverified, review provenance on site')
        (Path(temp)/'staging.json').write_text(json.dumps(meta, indent=2)+'\n')
        dest.mkdir()
        (Path(temp)/'staging.json').rename(dest/'staging.json')
        target.rename(dest/target.name)
    return meta


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--tau', type=Path)
    source.add_argument('--blocks', type=Path)
    p.add_argument('--operators', required=True, type=Path)
    p.add_argument('--expected', type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    expected = None
    if a.expected:
        expected = json.loads(a.expected.read_text())
        if not isinstance(expected, dict):
            p.error('expected a JSON object')
    meta = stage(a.tau or a.blocks, a.operators, a.out, a.tau is not None, expected)
    print('Staged 28 files. Review staging.json and check data origin separately.')
    if meta['reverse_equals_reconstruction']:
        print('Warning: single reverse equals the batch reconstruction byte for byte.')
