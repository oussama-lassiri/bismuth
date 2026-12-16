"""Extend a verified private BUW CPU pilot in a fresh directory, offline."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfile
from stage import stage

PILOT = "9cd00dee94438c0af7f321f4bce58b84794b3259ff9c80ef4a5bdea614e7b677"
SOURCES = {
    'candidate': '2161fa9197b50c1233adb6206f984a38d99e802d97421077fe1b3d174c74f644',
    'previous': '9baf87acbc085c630a0a3fb325562089957542a79504f395ce459753df7611ab',
    'prior': '483ce1c644ffcc31759c6614e35ed3068e15febf0510284287d4f1fa61cf11a2',
    'related': '25ad0a8e87369816d277dde9b5aa79e39bde72c26459585c620c013f24b0ce91',
    'stream': '33185266fb89322b6b28edcaa4622aaf7057609b498b2e653b43010d8e9f6a95'
}

DRAFTS = {
    'related': ('e65410f7961260b261f4708f6e236c45857116c5', '25ad0a8e87369816d277dde9b5aa79e39bde72c26459585c620c013f24b0ce91'),
    'stream': ('a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a', '33185266fb89322b6b28edcaa4622aaf7057609b498b2e653b43010d8e9f6a95'),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(root, paths):
    return ''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in sorted(paths))


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'Unexpected template for {old!r}')
    return src.replace(old, new)


def extend(pilot, related, stream, dest, scipy):
    checked = pilot / 'SHA256SUMS'
    if sha(checked) != PILOT:
        raise ValueError('Expected the BUW CPU 3.1 pilot manifest')
    original = {}
    for line in checked.read_text().splitlines():
        expected, name = line.split('  ')
        if sha(pilot / name) != expected:
            raise ValueError(f'Pilot mismatch at {name}')
        original[name] = pilot / name
    inputs = {}
    for tag, root in [('related',related), ('stream',stream)]:
        src = list((root/'src').glob('*.rs')) + list((root/'src/dirac').glob('*.rs'))
        if hashlib.sha256(manifest(root,src).encode()).hexdigest() != DRAFTS[tag][1]:
            raise ValueError(f'Unexpected {tag} sources')
        for p in src:
            inputs[Path(tag)/p.relative_to(root)] = p
    stage(original['bench_openblas.rs'],dest)
    for name,p in {**original,**inputs}.items():
        if name in ['bench_openblas.rs','build.sh','run.py','README.md']:
            continue
        (dest/name).parent.mkdir(exist_ok=True,parents=True)
        copyfile(p,dest/name)
    copyfile(original['README.md'],dest/'PILOT_3_1.md')
    copyfile(Path(__file__).with_name('BUW.md'),dest/'README.md')
    copyfile(Path(__file__).with_name('review.py'),dest/'review.py')
    source_ids = {}
    build_sources = []
    for tag, expected in SOURCES.items():
        root = dest/tag
        src = list((root/'src').glob('*.rs')) + list((root/'src/dirac').glob('*.rs'))
        source_ids[tag] = hashlib.sha256(manifest(root,src).encode()).hexdigest()
        if source_ids[tag] != expected:
            raise ValueError(f'Unexpected {tag} staged sources')
        with (root/'src/lib.rs').open('a') as f:
            f.write(f'\n#[doc(hidden)]\npub const BUW_SOURCE_ID: &str = "{expected}";\n')
        build_sources.extend(src)
    (dest/'BUILD_SOURCES.sha256').write_text(manifest(dest,build_sources))
    build = original['build.sh'].read_text()
    build = replace(build,'set -eu\n','set -eu\nsha256sum -c BUILD_SOURCES.sha256\n')
    build = replace(build,'candidate previous prior profile','candidate previous prior profile related stream')
    build = replace(build,' bench_openblas.rs -o',' -C target-feature=+avx2,+fma bench_openblas.rs -o')
    (dest/'build.sh').write_text(build)
    bench = dest/'bench_openblas.rs'
    code = replace(bench.read_text(),'variant=compensated threads=', 'variant=compensated pool_threads=')
    code = replace(code,'    let tstr: Vec<String> = times.iter()',
                   '    let source_id = bismuth::BUW_SOURCE_ID;\n    let tstr: Vec<String> = times.iter()')
    code = replace(code,'{verdict} {note}",','{verdict} source_id={source_id} {note}",')
    if scipy:
        i = code.index('// SAFETY: OpenBLAS exports with these exact signatures.')
        vendor = code[i:]
        for sym in ['openblas_get_config','openblas_set_num_threads','openblas_get_num_threads','cblas_zgemm']:
            vendor = replace(vendor, f'sym(h, "{sym}")', f'sym(h, "scipy_{sym}")')
        code = code[:i]+vendor
    bench.write_text(code)
    if scipy:
        with (dest/'README.md').open('a') as f:
            f.write('\nThis staging uses the SciPy LP64 OpenBLAS symbol prefix.\n')
    run = original['run.py'].read_text()
    run = replace(run,"'candidate','profile'] else 'previous'",
                  "'candidate','profile','related','stream'] else ('stream' if engine=='compensated' else 'previous')")
    run = replace(run, "engines=['candidate','previous','prior']",
                  "engines=['candidate','previous','prior','related','stream','compensated']")
    run = replace(run, "('previous','prior','candidate') else engine",
                  "('previous','prior','candidate','related','stream') else engine")
    run = replace(run, 'source_manifest=sha(', f'drafts={DRAFTS!r},source_ids={source_ids!r},build_sources=sha(\'BUILD_SOURCES.sha256\'),scipy_lp64={scipy},source_manifest=sha(')
    run = replace(run, '        result=np.fromfile(dest,', '''        if engine in ('related','stream') and digest!=sha(out/'0.related.bin'):
            raise RuntimeError('Related and stream output bytes differ')
        if digest!=sha(out/f'0.{engine}.bin'):
            print(f'Unstable output between processes for {engine}. Exclude it and review the logs.')
            failed=True
        result=np.fromfile(dest,''')
    run = replace(run, 'if budget > 1 or len(allowed)>budget:', '''topology = 'single pinned CPU'
if budget > 1 or len(allowed)>budget:
    topology = 'sysfs physical siblings'
    paths = {i:Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list') for i in allowed}
    if not all(p.is_file() for p in paths.values()):
        if args.case!='smoke' or not args.quick or len(allowed)!=budget:
            ap.error('Physical topology unavailable. Only a pinned quick smoke is supported.')
        topology = 'unverified logical CPUs, smoke only'
        print(topology)''')
    run = replace(run, "siblings=Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text()",
                  "siblings=paths[i].read_text() if topology=='sysfs physical siblings' else str(i)")
    run = replace(run, 'meta=dict(case=args.case,', 'meta=dict(case=args.case,topology=topology,')
    run = replace(run, 'if n==160:smoke(root)', '''cpu_flags=[set(x.split()) for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('flags')]
if not cpu_flags or not all({'avx2','fma'} <= x for x in cpu_flags):
    ap.error('Use AVX2/FMA CPUs for this kit')
if n==160:smoke(root)''')
    run = replace(run, 'expected=np.stack(list(audit(root,n,kind)))\nassert np.isfinite(expected).all()', '''expected=np.stack(list(audit(root,n,kind)))
assert np.isfinite(expected).all()
reference=out/'reference.csv'
fmt=lambda x:np.format_float_scientific(x,precision=36,unique=False,trim='k')
with reference.open('x') as f:
    print('real,imag',file=f)
    for z in expected.ravel():
        print(fmt(z.real)+','+fmt(z.imag),file=f)
meta['reference_sha256']=sha(reference)
(report/'metadata.json').write_text(json.dumps(meta,indent=2))''')
    (dest/'run.py').write_text(run)
    (dest/'SHA256SUMS').write_text(manifest(dest,[p for p in dest.rglob('*') if p.is_file()]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['pilot','related','stream','dest']:
        p.add_argument(name,type=Path)
    p.add_argument('--scipy-lp64',action='store_true',help='Only for a scipy_ prefixed LP64 OpenBLAS')
    a = p.parse_args()
    extend(a.pilot,a.related,a.stream,a.dest,a.scipy_lp64)

