"""Instrument the numerical draft in a disposable copy. No replacement in captured outputs."""
from pathlib import Path
import shutil
target=Path('paths')
target.mkdir()
shutil.copytree('../digit/src',target/'src')
p=target/'src/complex.rs'
s=p.read_text()
a=s.index('/// Structural cancellation')
s=s[:a]+'''pub static PROTECT: [std::sync::atomic::AtomicU8;441] =
    [const { std::sync::atomic::AtomicU8::new(0) };441];
'''+s[a:]
a=s.index('            let products = |c,r|',s.index('fn verify_cancelled('))
s=s[:a]+'''            PROTECT[x].fetch_or(1 << k,std::sync::atomic::Ordering::Relaxed);
'''+s[a:]
p.write_text(s)
src=Path('protected/alternate.rs').read_text()
a=src.index('fn main() {')
helper=r'''
// For each output half and each possible partner half, bound the magnitude
// of one term before the two operator applications. Inputs are column-major.
fn path_bounds(n: usize, left: &[MesonOp], right: &[MesonOp], f: &[Z], r: &[Z]) -> Vec<f64> {
    let h = n/2;
    let mag = |v:&Z| v[0].hypot(v[1]);
    let sides = |ops:&[MesonOp], m:&[Z]| {
        let peaks: Vec<f64> = m.chunks_exact(h).map(|col| col.iter().map(mag).fold(0., f64::max)).collect();
        ops.iter().map(|op| {
            let mut rows = vec![0f64;n];
            match op {
                Diagonal(d) => for i in 0..n {rows[i]=d[i].abs()},
                Paired(a)|Cross(a) => {
                    for col in a.chunks_exact(h) {
                        for i in 0..h {rows[i]=rows[i].max(mag(&col[i]));}
                    }
                    rows.copy_within(..h,h);
                }
            }
            let mut v = [[0f64;2];2];
            for i in 0..n {for j in 0..2 {
                v[i/h][j] = v[i/h][j].max(rows[i]*peaks[2*i+j]);
            }}
            (usize::from(matches!(op,Cross(_))),v)
        }).collect::<Vec<_>>()
    };
    let (a,b) = (sides(left,r),sides(right,f));
    let mut res = Vec::new();
    for (q,y) in b { for &(p,x) in &a {
        let mut v = 0f64;
        for i in 0..2 {for j in 0..2 {
            v=v.max(x[i][j^q]*y[j][i^p]);
        }}
        assert!(v.is_finite());
        res.push(v);
    }}
    res
}
'''
src=src[:a]+helper+src[a:]
src=src.replace('let mut scores=vec![0.;441];','''let phase=Instant::now();
                let bounds=path_bounds(n,&vw.0,&vw.1,&j.f,&j.r);
                let mut scores=vec![0.;441];''')
src=src.replace('                for (i,(sc,z))', '''                println!("ENVELOPE {table},{}",ms(phase));
                for (i,(sc,z))''')
src=src.replace('if mask != 3 && kappa > a.f("limit") {','''let extra=bounds[i]>0. && bounds[i]>=a.f("limit")*z[0].hypot(z[1]);
                    if extra {println!("PATH {table},{i}");}
                    if kappa > a.f("limit") || extra {''')
(target/'bench_openblas.rs').write_text(src)
