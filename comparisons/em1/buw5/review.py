"""Review every driver order before ranking a single CPU table cell."""
import csv
import hashlib
import json
import math
import re
import shlex
import statistics
import sys
import numpy as np
from pathlib import Path

SOURCE_IDS = {
    "integrated": "e87384f8ea63164a2de612b2cb04195ef2c8e04fe476ed5bd077db170cac7932",
    "candidate": "2161fa9197b50c1233adb6206f984a38d99e802d97421077fe1b3d174c74f644",
    "previous": "9baf87acbc085c630a0a3fb325562089957542a79504f395ce459753df7611ab",
    "prior": "483ce1c644ffcc31759c6614e35ed3068e15febf0510284287d4f1fa61cf11a2",
    "related": "25ad0a8e87369816d277dde9b5aa79e39bde72c26459585c620c013f24b0ce91",
    "stream": "33185266fb89322b6b28edcaa4622aaf7057609b498b2e653b43010d8e9f6a95"
}

RUSTC = "rustc 1.100.1 (20ddd0171 2026-11-25)\nbinary: rustc\ncommit-hash: 20ddd01716a87c0fcf06ae4752d85a4abc15bcdf\ncommit-date: 2026-11-25\nhost: x86_64-unknown-linux-gnu\nrelease: 1.100.1\nLLVM version: 23.1.5\n"
BUILD_SOURCES = "01a2a31384b90e6875ee5f1e4af75cf7218b4bec8fce62468f06c2a67dea056e"
INTEGRATED = "ed741822a159459be7322b2c0131d30ba836e149"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    d = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1048576), b''):
            d.update(part)
    return d.hexdigest()


def load_reference(folder, meta, ntables):
    path = folder.parent/'reference.csv'
    digest = meta.get('reference_sha256')
    if not path.is_file() and digest is None:
        return None
    check(path.is_file() and isinstance(digest,str), 'incomplete reference evidence')
    check(sha(path)==digest, 'reference digest mismatch')
    try:
        data = np.loadtxt(path,delimiter=',',skiprows=1,dtype=np.longdouble)
    except (OSError,ValueError) as err:
        raise ValueError('invalid reference array') from err
    check(data.shape==(ntables*441,2) and np.isfinite(data).all(),
          'invalid reference array')
    values = np.empty(ntables*441,dtype=np.clongdouble)
    values.real, values.imag = data[:,0], data[:,1]
    return values.reshape(ntables,441)


def compare_errors(path, got, want):
    try:
        reported = np.loadtxt(path,delimiter=',',skiprows=1,dtype=np.longdouble)
    except (OSError,ValueError) as err:
        raise ValueError('invalid error evidence') from err
    check(reported.shape==(441,2) and np.isfinite(reported[:,0]).all()
          and not np.isnan(reported[:,1]).any() and np.all(reported>=0), 'invalid errors')
    absolute = np.abs(got.astype(np.clongdouble)-want)
    relative = np.divide(absolute,np.abs(want),
        out=np.where(absolute==0,0,np.inf).astype(np.longdouble),
        where=np.abs(want)!=0)
    derived = np.column_stack([absolute,relative])
    scale = np.maximum(np.abs(reported),np.abs(derived))
    eps = np.finfo(np.float64).eps  # np.savetxt's default decimal path is double-precision.
    finite = np.isfinite(derived)
    check(np.array_equal(finite,np.isfinite(reported)) and
          np.all(np.abs(reported[finite]-derived[finite])<=8*eps*scale[finite]),
          'error evidence mismatch')
    return [(float(a),float(b)) for a,b in reported]


def validate_telemetry(sample):
    check(isinstance(sample, dict), 'invalid telemetry sample')
    check(set(sample) == {'time','load','thermal','throttle'}, 'invalid telemetry fields')
    check(type(sample['time']) in (float,int) and math.isfinite(sample['time']) and sample['time'] > 0,
          'invalid telemetry time')
    load = sample['load']
    check(isinstance(load, list) and len(load) == 3 and
          all(type(x) in (float,int) and math.isfinite(x) and x >= 0 for x in load),
          'invalid load telemetry')
    for name in ('thermal','throttle'):
        values = sample[name]
        check(isinstance(values, dict) and
              all(isinstance(k, str) and k and type(v) is int for k,v in values.items()),
              'invalid '+name+' telemetry')
    check(all(v >= 0 for v in sample['throttle'].values()), 'invalid throttle telemetry')


def assess_thermal(before, after):
    a,b = before['throttle'],after['throttle']
    if not a or a.keys() != b.keys():
        return 'unavailable'
    if any(b[k] < a[k] for k in a):
        return 'reset'
    return 'increased' if any(b[k] > a[k] for k in a) else 'unchanged'


def provenance_pending(meta):
    return meta['source']=='supplied, provenance requires review'


def validate_manifest(meta):
    case, n = meta['case'], meta['n']
    check({'smoke':160,'stress':800,'single':800,'batch6':800,'control':1300}.get(case)==n, 'case or dimension mismatch')
    check(meta['integrated']==INTEGRATED,'integrated revision mismatch')
    check('build_sources' in meta and 'source_ids' in meta,'missing build evidence')
    check(type(meta['quick']) is bool and meta['arch']=='x86_64', 'invalid platform or run mode')
    check(meta.get('rust')==RUSTC, 'compiler identity mismatch')
    check(meta['drafts']=={
        'related': ["e65410f7961260b261f4708f6e236c45857116c5","25ad0a8e87369816d277dde9b5aa79e39bde72c26459585c620c013f24b0ce91"],
        'stream': ["a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a","33185266fb89322b6b28edcaa4622aaf7057609b498b2e653b43010d8e9f6a95"]}, 'draft revision mismatch')
    check((meta['baseline'],meta['prior'],meta['candidate'])==(
        'ffa60e196a9d2efe38c03b2bb4c71bb7b79269dd', 'a2abe3897666962c395d8613ec0f252960e29bbf',
        'e4fd7cb7c4373de41f1414f207da250a876625b3'), 'historical revision mismatch')
    source = 'supplied, provenance requires review' if case in ('single','batch6') else 'generated control'
    if case in ('single','batch6'):
        check(re.fullmatch('[a-f0-9]{64}',meta['provider_manifest']),'provider manifest missing')
    check(meta['source']==source, 'source label mismatch')
    cpus = meta['affinity']
    check(all(type(i) is int and i>=0 for i in cpus),'invalid CPU')
    if len(cpus)>1:
        check(meta['topology']=='sysfs physical siblings' or
              (case=='smoke' and meta['quick'] and meta['topology']=='unverified logical CPUs, smoke only'),
              'unverified topology')
    check(set(meta['libs']) <= {'ob','mkl','blis'}, 'unknown vendor')
    ends = [f'b{i}' for i in range(6)] if case=='batch6' else ['gen1300' if n==1300 else 'single']
    times = ['gA','gB'] if n==1300 else ['t16','t24']
    if case=='batch6':
        times.extend(f't{i}' for i in range(19,24))
    needed = {f'{a}_{b}.bin' for a in ('F','R') for b in ends}
    needed.update(f'ops_{t}_{k}.bin' for t in times for k in ('diag','h'))
    check(needed <= set(meta['inputs']), 'missing input digest')
    for sha in [*meta['inputs'].values(), *meta['libs'].values(), meta['source_manifest']]:
        check(re.fullmatch('[a-f0-9]{64}',sha), 'invalid manifest digest')
    if 'reference_sha256' in meta:
        check(re.fullmatch('[a-f0-9]{64}',meta['reference_sha256']), 'invalid reference digest')
    attested = 'source_ids' in meta
    if attested:
        check(meta['source_ids']==SOURCE_IDS, 'source identity manifest mismatch')
    build_attested = 'build_sources' in meta
    if build_attested:
        check(meta['build_sources']==BUILD_SOURCES, 'build source manifest mismatch')
    builds = set()
    for line in meta['binaries'].splitlines():
        m = re.fullmatch(r'[a-f0-9]{64}  build/([a-z]+)/bench_openblas',line)
        check(m and m[1] not in builds, 'invalid binary record')
        builds.add(m[1])
    check(builds==set(SOURCE_IDS)|{'profile'}, 'missing binary')


def validate_log(path, meta, name, r, ntables, ms, wall, peak):
    rows = [s for s in path.read_text().splitlines() if s.startswith('RESULT what=tables ')]
    check(len(rows)==1,'missing or duplicate driver result')
    fields = [s.split('=',1) for s in shlex.split(rows[0])[1:]]
    d = dict(fields)
    check(len(d)==len(fields), 'duplicate log field')
    vendor = '-' in name
    engine = name if vendor or name=='compensated' else 'bismuth'
    check(d['engine']==engine and int(d['n'])==meta['n'] and int(d['round'])==r,'log cell mismatch')
    check(int(d['tables'])==ntables and d['kind']==('batch6' if ntables==6 else 'single'),'log tables mismatch')
    reps = 1 if meta['quick'] else 5
    samples = json.loads(d['samples'])
    check(isinstance(samples,list) and len(samples)==reps==int(d['reps']),'log sample count')
    check(all(type(x) in (float,int) and math.isfinite(x) and x>0 for x in samples),'invalid sample')
    check(min(samples)==float(d['min_ms']) and statistics.median(samples)==float(d['median_ms'])==ms,'log timing mismatch')
    check(float(d['vmhwm_mib'])==peak and 0<float(d['vmhwm_before_compute_mib'])<=peak,'log peak mismatch')
    cold = float(d['first_call_ms'])
    check(0<cold and wall*1000+0.001*reps>=sum(samples)+cold,'invalid first call or wall time')
    budget = len(meta['affinity'])
    if vendor:
        check(int(d['worker_threads'])==budget and int(d['vendor_threads'])==(1 if name.endswith('-outer') else budget),
              'vendor budget mismatch')
    else:
        check(int(d['pool_threads'])==budget,'worker budget mismatch')
    if 'source_ids' in meta:
        tag = 'stream' if name=='compensated' else 'previous' if vendor else name
        check(d.get('source_id')==meta['source_ids'][tag],
              'binary/source identity mismatch')


def read(folder):
    meta = json.loads((folder/'metadata.json').read_text())
    validate_manifest(meta)
    case = meta['case']
    ntables = 6 if case=='batch6' else 1
    rounds = 2 if meta['quick'] else 4
    engines = ['candidate','previous','prior','related','stream','integrated','compensated']
    for lib in ['ob','mkl','blis']:
        if lib in meta['libs']:
            engines.extend([lib+'-inner',lib+'-outer'])
    check(len(engines)>7,'missing vendor')
    expected = load_reference(folder,meta,ntables)
    telemetry = [json.loads(l) for l in (folder/'telemetry.jsonl').read_text().splitlines()]
    check(len(telemetry)==rounds*len(engines),'missing telemetry')
    for row in telemetry:
        check(isinstance(row,list) and len(row)==5, 'invalid telemetry row')
        validate_telemetry(row[3])
        validate_telemetry(row[4])
    check(len(set(meta['affinity']))==len(meta['affinity'])>0,'empty or repeated CPU')
    check(all(a[4]['time'] <= b[3]['time'] for a,b in zip(telemetry,telemetry[1:])), 'overlapping processes')
    seen, timings, hashes, bad, thermal = set(), {}, {}, set(), set()
    captures, capture_values, raw_complete = {}, {}, expected is not None
    with (folder/'results.csv').open() as f:
        for row in csv.DictReader(f):
            r, pos, i = (int(row[k]) for k in ['round','position','table'])
            name, digest = row['engine'], row['output_sha256']
            order = (engines[-(r//2):]+engines[:-(r//2)])[::(-1)**r]
            check(0<=r<rounds and 0<=pos<len(order) and order[pos]==name, 'order mismatch')
            check(0<=i<ntables and (r,name,i) not in seen,'duplicate or invalid table')
            seen.add((r,name,i))
            check(int(row['entries'])==441,'partial table')
            ms,wall,peak = (float(row[k]) for k in ['median_ms','process_sec','peak_mib'])
            check(all(math.isfinite(x) and x>0 for x in [ms,wall,peak]),'invalid timing')
            check(timings.setdefault((name,r),(ms,wall,peak))==(ms,wall,peak),'inconsistent timing')
            tr,tp,tn,before,after = telemetry[r*len(engines)+pos]
            check((tr,tp,tn)==(r,pos,name) and before['time']<after['time'],'telemetry mismatch')
            a,b = before['throttle'],after['throttle']
            check(row['throttle']==assess_thermal(before,after), 'throttle assessment mismatch')
            if row['throttle']!='unchanged' or not a or a!=b:
                thermal.add(row['throttle'] if row['throttle']!='unchanged' else 'inconsistent')
            check(len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'invalid digest')
            capture = folder.parent/f'{r}.{name}.bin'
            if capture.is_file():
                actual = captures.setdefault(capture, sha(capture))
                check(actual==digest, 'capture digest mismatch')
                if expected is not None and capture not in capture_values:
                    values = np.fromfile(capture,'<c16')
                    check(values.size==ntables*441 and np.isfinite(values).all(),
                          'invalid raw capture')
                    capture_values[capture] = values.reshape(ntables,441)
            else:
                raw_complete = False
            if i==0:
                validate_log(folder/f'{r}.{name}.log',meta,name,r,ntables,ms,wall,peak)
            if hashes.setdefault(name,digest)!=digest:
                bad.add(name)
            error_path = folder/f'{r}.{name}.{i}.errors.csv'
            if expected is not None and capture.is_file():
                err = compare_errors(error_path,capture_values[capture][i],expected[i])
            else:
                with error_path.open() as ef:
                    err = [(float(e['absolute']),float(e['relative'])) for e in csv.DictReader(ef)]
            check(len(err)==441 and all(a>=0 and b>=0 for a,b in err),'invalid errors')
            failures = [j for j,(_,b) in enumerate(err) if b>1e-12]
            check(len(failures)==int(row['count_gt_1e-12']),'error count mismatch')
            check('+'.join(map(str,failures))==row['bad_indices'],'indices mismatch')
            worst = int(row['worst'])
            check(0<=worst<len(err) and err[worst][1]==max(b for a,b in err),'worst entry mismatch')
            check(all(math.isclose(float(row[key]),max(x[j] for x in err),rel_tol=1e-15)
                      for j,key in enumerate(('max_abs','max_rel'))),'maximum error mismatch')
            if failures or not all(math.isfinite(a+b) for a,b in err):
                bad.add(name)
    check(len(seen)==ntables*rounds*len(engines),'missing engine, order or table')
    check(hashes['previous']==hashes['prior']==hashes['candidate'],'pilot mismatch')
    check(hashes['related']==hashes['stream'],'draft mismatch')
    if hashes['integrated']!=hashes['stream']:
        print('Integrated and stream differ in output bytes. Inspect before accepting.')
        bad.add('integrated')
    return meta, timings, hashes, bad, thermal, raw_complete, 'source_ids' in meta and 'build_sources' in meta


def review(folders):
    check(len(set(p.resolve() for p in folders))==len(folders),'same folder twice')
    runs = [read(f) for f in folders]
    windows = []
    for path in folders:
        entries = [json.loads(line) for line in (path/'telemetry.jsonl').read_text().splitlines()]
        windows.append((min(x[3]['time'] for x in entries), max(x[4]['time'] for x in entries)))
    windows.sort()
    check(all(a[1]<b[0] for a,b in zip(windows,windows[1:])), 'overlapping or copied runs')
    first = runs[0][0]
    reject, flags, leaders = set(), set(), []
    for meta, _, hashes, bad, thermal, _, _ in runs:
        check(meta==first,'metadata mismatch, split the cells or allocations')
        reject.update(bad)
        flags.update(thermal)
        reject.update(k for k in hashes if hashes[k]!=runs[0][2][k])
    print(first['case'],first['source'],'excluded',sorted(reject),'thermal',sorted(flags))
    for _, timings, _, _, _, _, _ in runs:
        rows = []
        for name in sorted(runs[0][2]):
            t = [v for (k,_),v in timings.items() if k==name]
            ms,wall,peak = zip(*t)
            rows.append((statistics.median(ms),name,statistics.median(wall),max(peak)))
        eligible = []
        for ms,name,wall,peak in sorted(rows):
            print(name,ms,'ms',round(wall,4),'s process',peak,'MiB',
                  'excluded' if name in reject else 'strict pass')
            if name not in reject:
                eligible.append((ms,name))
        leaders.append(eligible[0][1] if eligible and
                       (len(eligible)==1 or eligible[0][0]<eligible[1][0]) else None)
    reasons = []
    if provenance_pending(first): reasons.append('input provenance is unverified')
    if not all(run[5] for run in runs): reasons.append('raw output/reference replay is unavailable')
    if not all(run[6] for run in runs): reasons.append('binary/source attestation is unavailable')
    if flags: reasons.append('thermal gate did not pass')
    if first['quick']: reasons.append('quick run is diagnostic only')
    if len(runs)<2: reasons.append('fewer than two independent returns')
    if None in leaders: reasons.append('at least one return has no unique eligible leader')
    if len(set(leaders))!=1: reasons.append('leader is not stable across returns')
    unresolved = bool(reasons)
    if unresolved:
        print('Unresolved:', '; '.join(reasons)+'. Inspect raw timings, errors and independent runs.')
    else:
        print('Lowest eligible median in each supplied run',leaders[0],
              'Verify provenance, independence, variability and the hardware gate separately.')
    if reject:
        raise SystemExit(1)
    if unresolved:
        raise SystemExit(2)


if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('Pass one or more matching return directories')
    review([Path(s) for s in sys.argv[1:]])

