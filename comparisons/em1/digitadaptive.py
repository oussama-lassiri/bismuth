"""Experimental size-sensitive screen and reuse. Original results remain intact."""
from pathlib import Path
src=Path('paths/bench_openblas.rs').read_text()
src=src.replace('let mag = |v:&Z| v[0].hypot(v[1]);','''// Moderate synthetic scope only. Squared magnitudes avoid a sqrt
    // per input. The clipping here is an assertion, never a data change.
    let mag = |v:&Z| {
        let q = v[0]*v[0]+v[1]*v[1];
        assert!((1e-68..=1e68).contains(&q) || (v[0]==0. && v[1]==0.));
        q
    };''')
src=src.replace('rows[i]=d[i].abs()', 'rows[i]=mag(&[d[i],0.])')
src=src.replace('res.push(v);','res.push(v.sqrt());')
src=src.replace('bounds[i]>=a.f("limit")*z[0].hypot(z[1])','bounds[i]*(n as f64*f64::EPSILON/2.) >= 1e-12*z[0].hypot(z[1])')
src=src.replace('                for (i,(sc,z))','''                let mut cached = (usize::MAX, Vec::new());
                let mut cached_r = (usize::MAX, Vec::new());
                for (i,(sc,z))''')
src=src.replace('let lhs=project(n,vw.0[i%21],&j.f);','''if cached.0!=i%21 {cached=(i%21,project(n,vw.0[i%21],&j.f));}
                        let lhs=&cached.1;''')
src=src.replace('let rhs=project(n,vw.1[i/21],&j.r);','''if cached_r.0!=i/21 {cached_r=(i/21,project(n,vw.1[i/21],&j.r));}
                        let rhs=&cached_r.1;''')
Path('paths/adaptive').mkdir()
Path('paths/adaptive/bench_openblas.rs').write_text(src)
