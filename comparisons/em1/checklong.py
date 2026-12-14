"""Check repeated same-sign bins, cancellation across normalization and extreme products."""
from pathlib import Path
import subprocess
import tempfile
src=Path('src/cholesky.rs').read_text()
fn='fn inverse_dot'+src.split('pub(crate) fn inverse_dot',1)[1].split('\n}',1)[0]+'\n}'
main=r'''
fn main() {
    for k in [131071,131072,131073,262149,640000] {
        let v = f64::MAX;
        let low = f64::from_bits(1);
        for tail in [low,1.0,1e-300,1e220] {
            for x in [v,-v,1.0,-1.0,low,-low] {
                let t = std::iter::repeat((x,v)).take(k)
                        .chain([(tail,-1.)])
                        .chain(std::iter::repeat((-x,v)).take(k));
                assert_eq!(inverse_dot(t,1.).to_bits(),tail.to_bits());
            }
        }
    }
    assert!(inverse_dot([(f64::INFINITY,0.)].into_iter(),1.).is_nan());
    assert_eq!(inverse_dot([(f64::NEG_INFINITY,1.)].into_iter(),1.),f64::INFINITY);
    println!("120 long cancellation and 2 nonfinite checks passed");
}'''
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'check.rs'
    exe=Path(d)/'bench_openblas'
    p.write_text(fn+main)
    subprocess.run(['rustc','--edition=2021','-O','-C','overflow-checks=yes',p,'-o',exe],check=True)
    subprocess.run([exe],check=True)
