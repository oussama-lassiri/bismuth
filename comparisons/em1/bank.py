"""Generate each operator bank from its field and seeded basis, without any propagators."""
from pathlib import Path
src=Path('bench_openblas.rs').read_text()
a=src.index('    let mut v = vec!',src.index('fn stage_prep('))
b=src.index('    let fwd = read_f64',a)
src=src[:a]+'''    for t in slices {
        let mut v=vec![[0.0;2];nrow*n_ev];
        basis_slice(t,nrow,n_ev,&mut v);
        if t==16 || t==24 { write_bin(&out.join(format!("V{t}.bin")), &v); }
        let bank=build_bank(&gf,&v,t,n_ev);
        bank.save(&out,&format!("t{t}"));
        println!("RESULT operator_t={t}");
    }
    if a.get("banks-only","0")=="1" {return;}
'''+src[b:]
Path('bank.rs').write_text(src)
