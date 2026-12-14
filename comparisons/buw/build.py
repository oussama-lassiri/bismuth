"""Offline builders. Resolve and inspect each vendor in a separate process."""
import ctypes as C
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

FLAGS = ['--edition=2021','-O','-C','codegen-units=1','-C','llvm-args=-align-all-functions=6']
LIBS = {'openblas':'openblas','mkl':'mkl_rt','blis':'blis'}


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda: f.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()


def probe(tag):
    name = LIBS[tag]
    path = os.environ.get(tag.upper()+'_LIB') or ctypes.util.find_library(name) or 'lib'+name+'.so'
    lib = C.CDLL(path)
    lib.cblas_zgemm
    if tag=='openblas':
        lib.openblas_get_config.restype = C.c_char_p
        version = lib.openblas_get_config().decode()
        if 'USE64BITINT' in version:
            raise ValueError('LP64 OpenBLAS required')
    elif tag=='mkl':
        buf = C.create_string_buffer(512)
        lib.MKL_Get_Version_String(buf,len(buf))
        version = buf.value.decode()
    else:
        lib.bli_info_get_version_str.restype = C.c_char_p
        version = lib.bli_info_get_version_str().decode()
        if lib.bli_info_get_blas_int_type_size()!=32:
            raise ValueError('LP64 BLIS required')
    class Info(C.Structure):
        _fields_ = [('name',C.c_char_p),('base',C.c_void_p),('sym',C.c_char_p),('addr',C.c_void_p)]
    info = Info()
    if not C.CDLL(None).dladdr(lib.cblas_zgemm,C.byref(info)):
        raise RuntimeError('cannot identify cblas_zgemm')
    target = Path(os.fsdecode(info.name)).resolve(strict=True)
    print(json.dumps([str(target),version,sha(target)]))


def build(root, out, requested, suites):
    manifest = {}
    vendor = {}
    for tag in requested:
        response = sp.check_output([sys.executable,__file__,tag],text=True)
        path,version,digest = json.loads(response)
        vendor[tag] = Path(path)
        manifest[tag] = dict(version=version,library_sha256=digest)
    if len(set(vendor.values()))!=len(vendor):
        raise ValueError('duplicate vendor libraries')
    for tag in ('candidate','previous'):
        src = root/'src'
        if tag=='previous':
            src = shutil.copytree(src,out/'previous-src')
            shutil.copyfile(root/'previous.rs',src/'complex.rs')
        sp.run(['rustc',*FLAGS,'--crate-type=rlib','--crate-name=bismuth',src/'lib.rs',
                '-o',out/f'lib{tag}.rlib'],check=True)
        manifest[tag] = dict(version=(root/(tag+'.txt')).read_text().strip())
    for tag,meta in manifest.items():
        meta['executables'] = {}
        for case in suites:
            suite = 'projection' if case=='projection' else 'meson'
            source = root/'comparisons'/suite/'bench_openblas.rs'
            options = ['--cfg','batch'] if case=='batch' else []
            if tag in vendor:
                lib = vendor[tag]
                options += ['--cfg','vendor','-C',f'link-arg={lib}','-C',f'link-arg=-Wl,-rpath,{lib.parent}']
            if tag not in vendor or suite=='meson':
                rlib = tag if tag not in vendor else 'candidate'
                options += ['--extern',f'bismuth={out}/lib{rlib}.rlib']
            exe = out/tag/case/'bench_openblas'
            exe.parent.mkdir(parents=True)
            sp.run(['rustc',*FLAGS,*options,source,'-o',exe],check=True)
            deps = sp.check_output(['ldd',exe],text=True)
            paths = [Path(s.split(' => ')[1].split(' (0x')[0].strip()).resolve()
                     for s in deps.splitlines() if ' => /' in s]
            blas = [p for p in paths if any(k in p.name for k in ('libmkl_rt','libblis','libopenblas'))]
            if 'not found' in deps or blas != ([vendor[tag]] if tag in vendor else []):
                raise RuntimeError(f'{tag} linkage mismatch for {case}')
            meta['executables'][case] = sha(exe)
    return manifest


if __name__=='__main__':
    probe(sys.argv[1])
