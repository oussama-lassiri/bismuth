"""Instrument a disposable source copy for attribution. Never use these timings to rank engines."""
from pathlib import Path
import hashlib
import sys
import shutil
tree=Path(sys.argv[1])
target=Path(sys.argv[2])
shutil.copytree(tree/'src',target/'src')
p=target/'src/complex.rs'
s=p.read_text()
assert hashlib.sha1(f'blob {len(s.encode())}\0'.encode()+s.encode()).hexdigest()=='94172ae8f838c8ace14321671f56546cc7d57283'
a=s.index('    let (s, nn)',s.index('fn verify_cancelled('))
b=s.index('\n}',a)
fn=s[a:b].replace('            let re = crate::cholesky::inverse_dot','            real += 1;\n            let re = crate::cholesky::inverse_dot').replace('            let im = crate::cholesky::inverse_dot','            imag += 1;\n            let im = crate::cholesky::inverse_dot')
assert 'real +=' in fn and 'imag +=' in fn
p.write_text(s[:a]+'''    let timer = std::time::Instant::now();
    let (mut real, mut imag) = (0usize,0usize);
'''+fn+'''
    eprintln!("VERIFY n={n} entries={} real={real} imag={imag} verify_ms={:.3}",out.len(),timer.elapsed().as_secs_f64()*1000.);'''+s[b:])
