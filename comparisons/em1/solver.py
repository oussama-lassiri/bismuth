from pathlib import Path
src=Path('../verify/bench_openblas.rs').read_text()
s=src[src.index('fn stage_cpu('):src.index('    // CPU projection')]
s=s.replace('stage_cpu','matched').replace('    let mon = Monitor::start(true);','''    assert!((1..=16).contains(&nrhs) && n_ev == 200 && t_src == 16);
    let mut basis = vec![[0.0; 2]; 41472*nrhs];
    basis_slice(16, 41472, nrhs, &mut basis);
    if a.get("mode","solve") == "export" {
        write_bin(Path::new("rhs.bin"), &basis);
        return;
    }
    assert!(read_z(Path::new("rhs.bin")) == basis);
    let start = Instant::now();''')
s=s[:s.index('    let mut vall')] + s[s.index('    // The first'):]
s=s.replace('vall[(t_src * n_ev + k) * nrow..]', 'basis[k * nrow..]')
s=s.replace('    let t0 = Instant::now();', '''
    println!("RESULT setup_ms={:.1} hwm_mib={:.1}", ms(start), vmhwm_mib());
    if a.get("mode","solve") == "check" {
        for r in 0..nrhs {
            let path=format!("{}.s{}",a.s("prop"),r);
            let raw = std::fs::read(path).unwrap();
            assert_eq!(raw.len(),28+vol*192);
            for (p,v) in [48,24,24,24,0].into_iter().enumerate(){
                assert_eq!(i32::from_le_bytes(raw[p*4..p*4+4].try_into().unwrap()),v);
            }
            let mut x = vec![[[[0.0;2];3];4];vol];
            for (ix,spinor) in raw[28..].chunks_exact(192).enumerate() {
                let v=&mut x[lat.eo_of_lex[ix]];
                for (j,a) in spinor.chunks_exact(8).enumerate() {
                    v[j/6][j/2%3][j%2]=f64::from_le_bytes(a.try_into().unwrap());
                }
            }
            let rr=true_rel_residual(&op,&x,&bs[r]);
            println!("RESULT openQCD rhs={r} true_rel_res={rr:.12e}");
            assert!(rr <= TOL);
        }
        return;
    }
    let t0 = Instant::now();''')
s=s.replace("let (xs, st) = solve_mrhs_bicgstab(\u0026op, \u0026bs, TOL, MAX_ITERS as usize);", """let (xs, st) = if a.get("mode","solve") == "single" {
        assert_eq!(nrhs,1);
        let (x,s)=bismuth::dirac::solver::solve_single_bicgstab(\u0026op,\u0026bs[0],TOL,MAX_ITERS as usize);
        (vec![x],s)
    } else {solve_mrhs_bicgstab(\u0026op,\u0026bs,TOL,MAX_ITERS as usize)};""")
s+='''    println!("RESULT hwm_mib={:.1}",vmhwm_mib());
    assert!(res_ind <= TOL);
}
'''
src=src.replace('fn main() {',s+'fn main() {').replace('match sub.as_str() {','match sub.as_str() {\n        "matched" => matched(&a),')
Path('../verify/matched.rs').write_text(src)
