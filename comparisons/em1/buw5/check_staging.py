"""Check both v4 supplied cases against an on-site staging manifest."""
import hashlib
import json
from pathlib import Path
import sys


def check(root, single, batch):
    record=json.loads((root/'staging.json').read_text())
    d=root/'s3_nev200'
    names={f'ops_t{t}_{tag}.bin' for t in (16,19,20,21,22,23,24) for tag in ('diag','h')}
    original=names|{f'F_b{i}.bin' for i in range(6)}|{'R_single.bin'}
    all_names=original|{f'R_b{i}.bin' for i in range(6)}|{'F_single.bin'}
    if set(record['outputs'])!=all_names or set(record['supplied'])!=original:
        raise ValueError('unexpected staged files')
    for name in all_names:
        actual=hashlib.sha256((d/name).read_bytes()).hexdigest()
        if record['outputs'][name]!=actual or (name in original and record['supplied'][name]!=actual):
            raise ValueError('staged bytes changed at '+name)
    if record['outputs']['F_single.bin']!=record['outputs']['F_b5.bin']:
        raise ValueError('the forward t24 blocks differ')
    for case,folder in [('single',single),('batch6',batch)]:
        meta=json.loads((folder/'metadata.json').read_text())
        if (meta['case'],meta['n'],meta['quick'])!=(case,800,False) or meta['inputs']!=record['outputs']:
            raise ValueError('case or inputs differ at '+case)
    print('Both case manifests match all 28 files. External manifest supplied:',record['matched_manifest'])
    print('Origin and benchmark results still need separate review.')


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
