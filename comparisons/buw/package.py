"""Pack only the verified Rust library subset and benchmark scripts. Requires a clean checkout."""
import hashlib
from pathlib import Path
import subprocess as sp
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NEW = '340a851466654345917eb2fe226116782e788060'
OLD = '1fd54773ae809c29e33506412ab1e962dd5cf73d'
FILES = sorted(str(x.relative_to(ROOT)) for x in (ROOT/'src').glob('*.rs')
               if x.name not in ('ffi_openblas.rs','dl.rs'))+[
    'src/bin/bench/meson.rs','comparisons/meson/bench_openblas.rs',
    'comparisons/meson/batch.rs','comparisons/src/native/trace.rs',
    'comparisons/meson/input.py','comparisons/meson/reference.py',
    'comparisons/projection/bench_openblas.rs']
HANDOFF = ['README.md','run.sbatch','run.py','build.py','cases.py','measure.py','report.py']


def pack(dst, files):
    files['candidate.txt'] = (NEW+'\n').encode()
    files['previous.txt'] = (OLD+'\n').encode()
    files['SHA256SUMS'] = ''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n'
                                  for k,v in sorted(files.items())).encode()
    with zipfile.ZipFile(dst,'x') as z:
        for name,data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo('bismuth-buw/'+name),data,compress_type=zipfile.ZIP_DEFLATED)


if __name__=='__main__':
    def get(ref,name):
        return sp.check_output(['git','show',ref+':'+name],cwd=ROOT)
    files = {path:get(NEW,path) for path in FILES}
    for path in FILES:
        if path.startswith('src/') and path!='src/complex.rs' and files[path]!=get(OLD,path):
            raise ValueError('baseline needs more than complex.rs')
    files['previous.rs'] = get(OLD,'src/complex.rs')
    for name in HANDOFF:
        files[name] = get('HEAD','comparisons/buw/'+name)
    pack(sys.argv[1],files)
