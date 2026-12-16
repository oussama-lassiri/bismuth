"""Validate the saved connected tables against the site's own independent outputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from review import read, sha
from verify_input import verify, unique


def errors(data, target):
    absolute = np.abs(data.astype(np.clongdouble)-target.astype(np.clongdouble))
    return np.divide(absolute,np.abs(target.astype(np.clongdouble)),
                     out=np.where(absolute==0,0,np.inf).astype(np.longdouble),
                     where=target!=0)


def site(root, hashes, directory, folders, output):
    inputs = verify(root, hashes)
    spec = json.loads((directory/'site.json').read_text(), object_pairs_hook=unique)
    for key in ('configuration','basis','operator_order','solver','reference_code','boundary','precision'):
        if not isinstance(spec.get(key),str) or not spec[key].strip():
            raise ValueError('Missing provenance field '+key)
    if spec['input_sha256'] != sha(hashes):
        raise ValueError('Different input manifest')
    targets = {}
    for case, count in [('single',1),('batch6',6)]:
        file = directory/(case+'.bin')
        if sha(file) != spec['outputs'][file.name] or file.stat().st_size != count*441*16:
            raise ValueError('Invalid site reference for '+case)
        array = np.fromfile(file,'<c16').reshape(count,441)
        if not np.isfinite(array).all():
            raise ValueError('Nonfinite site reference')
        targets[case] = array
    rows = []
    seen = set()
    failures = set()
    for folder in folders:
        meta,times,_,bad,_,complete,attested = read(folder)
        case = meta['case']
        if (case not in targets or case in seen or inputs != meta['inputs'] or
                sha(hashes)!=meta['provider_manifest'] or not complete or not attested or meta['quick']):
            raise ValueError('Expected two distinct full cases for these exact inputs')
        seen.add(case)
        failures.update((case,name) for name in bad)
        for name,r in times:
            raw = folder.parent/f'{r}.{name}.bin'
            target = targets[case]
            got = np.fromfile(raw,'<c16').reshape(target.shape)
            for table,err in enumerate(errors(got,target)):
                for j,rel in enumerate(err):
                    rows.append((case,r,name,table,j%21,j//21,str(rel)))
                    if not rel<=1e-12:
                        failures.add((case,name))
    if seen!=set(targets):
        raise ValueError('Incomplete site comparison')
    with output.open('x') as out:
        writer = csv.writer(out)
        writer.writerow(['case','round','engine','table','sink','source','relative'])
        writer.writerows(rows)
    print('Site manifest SHA-256',sha(directory/'site.json'))
    print('Excluded by numerical checks',sorted(failures))
    print('Check operator definitions, provenance and timing eligibility separately.')
    if failures:
        raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','expected','site','single','batch6','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    a=parser.parse_args()
    site(a.data,a.expected,a.site,[a.single,a.batch6],a.out)
