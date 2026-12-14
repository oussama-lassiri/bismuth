"""Recompute flagged entries on this moderate-scale workload only. For accuracy experiments."""
from pathlib import Path
src=Path('bench_openblas.rs').read_text()
trial=Path('../work/comparisons/meson/compensated.rs').read_text()
code=trial[trial.index('// TwoSum'):trial.index('fn main()')]
src=src.replace('fn main() {', 'use bismuth::complex::MesonOp::{Cross,Diagonal,Paired};\n'+code+'fn main() {')
idx=src.index('            for rep in 0..=reps {',src.index('fn stage_tables('))
end=src.index('            note = format!',idx)
src=src[:idx]+'''            assert_eq!(nthreads,4);
            for (table, ((j,vw),o)) in jobs.iter().zip(&views).zip(outs.iter_mut()).enumerate() {
                let t0 = Instant::now();
                meson_correlators(n,&vw.0,&vw.1,&j.f,&j.r,&mut work,o);
                times.push(ms(t0));
                let parts=&work[n*n*28..];
                assert_eq!(parts.len(),n.pow(2).div_ceil(4096)*441);
                let mut scores=vec![0.;441];
                for chunk in parts.chunks_exact(441) {
                    for (sc, &[x,y]) in scores.iter_mut().zip(chunk) { *sc+=x.hypot(y); }
                }
                for (i,(sc,z)) in scores.into_iter().zip(o.iter_mut()).enumerate() {
                    let kappa = sc/z[0].hypot(z[1]);
                    let before=*z;
                    let begin=Instant::now();
                    if kappa > a.f("limit") {
                        let lhs=project(n,vw.0[i%21],&j.f);
                        let rhs=project(n,vw.1[i/21],&j.r);
                        let mut sum = [[0.; 2]; 2];
                        for (k, &[x,y]) in lhs.iter().enumerate() {
                            let [u,v] = rhs[k%n*n+k/n];
                            add(&mut sum[0], -x, u);
                            add(&mut sum[0], y, v);
                            add(&mut sum[1], -x, v);
                            add(&mut sum[1], -y, u);
                        }
                        *z=sum.map(|[a,b]| a+b);
                    }
                    println!("PROBE {table},{i},{kappa},{},{},{},{},{:.4}",before[0],before[1],z[0],z[1],ms(begin));
                }
            }
''' +src[end:]
Path('probe.rs').write_text(src)
