"""Stage the comparison-only vendor + Bismuth exact verification build.

Inputs are a src directory and the BUW LP64 bench_openblas.rs. Only the
pinned source files below are accepted. Supply a new scratch output directory.
Use 'tables --engine ob-outer' or 'tables --engine ob-inner' with this copy.
The result is a hybrid even if no components trigger. Never relabel it as
standalone OpenBLAS. Keep the unmodified driver for separate pure vendor runs.
"""
from pathlib import Path
import argparse,hashlib,shutil

WRAPPER = """
// Comparison only. Run after the last vendor call on the same CPU mask.
pub fn verify_vendor(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>],
                     f: &[[f64;2]], r: &[[f64;2]], ops: &[[f64;2]], out: &mut [[f64;2]]) {
    let nn = n*n;
    let banks = sink.len() + source.len();
    assert_eq!(ops.len(), banks*nn);
    assert_eq!(out.len(), sink.len()*source.len());
    let mut norms = vec![[0.;4]; banks];
    each(crate::pool::threads() > 1, ops.chunks_exact(nn).zip(&mut norms), |_,(block,dst)| {
        *dst = block.iter().fold([0.;4], |mut m,&[r,i]| {
            m[0] += r.abs(); m[1] = fmax(m[1], r.abs());
            m[2] += i.abs(); m[3] = fmax(m[3], i.abs());
            m
        });
    });
    verify_cancelled(n, sink, source, f, r, ops, &[], 0, 0, &norms, out);
}
"""

def read_pinned(path,digest):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f'wrong revision or driver ABI for {path.name}')
    return data.decode()

def replace_once(text,before,after):
    if text.count(before)!=1:
        raise ValueError('driver insertion point changed')
    return text.replace(before,after)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('driver',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    library=read_pinned(a.src/'complex.rs','2f618781cde61c3c02166cc10f2eab4b727020fcea3fe6cdee9b0ab6962bee16')
    driver=read_pinned(a.driver,'e90f968d91c5d15a4993f6068cd0545ee14cd137df7e4059c1a3520bcb33d374')
    boundary='\n}\n\nstruct GpuMeson'
    driver=replace_once(driver,boundary,'\n    bismuth::complex::verify_vendor(n, sink, source, f, r, ops, out);'+boundary)
    driver=replace_once(driver,'let engine = a.s("engine");',
        'let engine = a.s("engine");\n    assert!(matches!(engine.as_str(), "ob-inner" | "ob-outer"));')
    driver=replace_once(driver,'mode={} worker_threads=','repair=bismuth-exact mode={} worker_threads=')
    driver=replace_once(driver,'RESULT what=tables engine=','RESULT what=tables engine=hybrid-')
    if a.out.resolve().is_relative_to(a.src.resolve()):
        raise ValueError('use separate scratch output')
    a.out.mkdir()
    shutil.copytree(a.src,a.out/'src',ignore=shutil.ignore_patterns('complex.rs'))
    (a.out/'src/complex.rs').write_text(library+WRAPPER)
    (a.out/'bench_openblas.rs').write_text(driver)

if __name__=='__main__':
    main()
