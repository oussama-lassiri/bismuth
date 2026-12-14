"""Write the checked single-source solution in the same site order as openQCD."""
from pathlib import Path
src=Path('matched.rs').read_text()
a=src.index('fn matched(')
b=src.index('\n}',a)
part=src[a:b].replace('TOL','tolerance')
i=part.index('    let start = Instant::now();')
part=part[:i]+'''    let tolerance=a.f("tolerance");
    assert!(nrhs==1 && tolerance>0. && tolerance<=1e-10);
    println!("CHECK requested={tolerance:.3e}");
'''+part[i:]
part=part.replace('res_ind = res_ind.max(true_rel_residual(&op, &xs[r], &bs[r]));','''let rr=true_rel_residual(&op,&xs[r],&bs[r]); assert!(rr.is_finite() && rr<=tolerance); res_ind=rr;''')
part+='''
    assert!(st.max_true_rel_res.is_finite() && st.max_true_rel_res<=tolerance);
    let mut dst=std::io::BufWriter::new(std::fs::File::create_new(a.s("solution")).unwrap());
    for &site in &lat.eo_of_lex {
        for spin in &xs[0][site] { for color in spin { for x in color {
            assert!(x.is_finite());
            std::io::Write::write_all(&mut dst,&x.to_le_bytes()).unwrap();
        }}}
    }
    std::io::Write::flush(&mut dst).unwrap();'''
Path('tolerance.rs').write_text(src[:a]+part+src[b:])
