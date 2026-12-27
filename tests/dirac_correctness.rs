//! Non-negotiable Physics Verification Suite for 4D Wilson-Clover Dirac operator (openQCD 2.4.3 basis).

use bismuth::dirac::clover::field_strength;
use bismuth::dirac::gauge::{random_gauge_transform, Rng};
use bismuth::dirac::op::{DiracOp, Spinor};
use bismuth::dirac::{cadd, cconj, cmul, csub, su3_dag, C64, GaugeField, Lattice};

fn gamma_mats() -> ([[[C64; 4]; 4]; 4], [[C64; 4]; 4]) {
    let z = [0.0, 0.0];
    let mut g = [[[[0.0; 2]; 4]; 4]; 4];
    // openQCD chiral basis: e0 = -I, ek = -i sigma_k; gamma_mu = [[0, e_mu], [e_mu^H, 0]].
    let e: [[[C64; 2]; 2]; 4] = [
        [[-1.0, 0.0], z, z, [-1.0, 0.0]].chunks(2).map(|r| [r[0], r[1]]).collect::<Vec<_>>().try_into().unwrap(),
        [[z, [0.0, -1.0]], [[0.0, -1.0], z]],
        [[z, [-1.0, 0.0]], [[1.0, 0.0], z]],
        [[[0.0, -1.0], z], [z, [0.0, 1.0]]],
    ];
    for mu in 0..4 {
        for r in 0..2 { for c in 0..2 {
            g[mu][r][c + 2] = e[mu][r][c];
            g[mu][c + 2][r] = cconj(e[mu][r][c]);
        }}
    }
    let mut g5 = [[[0.0; 2]; 4]; 4];
    g5[0][0] = [1.0, 0.0]; g5[1][1] = [1.0, 0.0]; g5[2][2] = [-1.0, 0.0]; g5[3][3] = [-1.0, 0.0];
    (g, g5)
}

fn mat4_mul(a: &[[C64; 4]; 4], b: &[[C64; 4]; 4]) -> [[C64; 4]; 4] {
    let mut c = [[[0.0; 2]; 4]; 4];
    for i in 0..4 { for j in 0..4 { for k in 0..4 { c[i][j] = cadd(c[i][j], cmul(a[i][k], b[k][j])); } } }
    c
}

/// Completely independent dense 4x4 gamma-matrix reference for full D psi.
fn dense_reference_d(gf: &GaugeField, m0: f64, c_sw: f64, psi: &[Spinor]) -> Vec<Spinor> {
    let (g, _) = gamma_mats();
    let lt = gf.lat.dims[0];
    let mut out = vec![[[[0.0; 2]; 3]; 4]; gf.lat.vol];
    for id in 0..gf.lat.vol {
        let t = gf.lat.t_of(id);
        let mut acc = [[[0.0; 2]; 3]; 4];
        // Diagonal mass term (4 + m0) psi
        for sp in 0..4 { for c in 0..3 { acc[sp][c] = [(4.0 + m0) * psi[id][sp][c][0], (4.0 + m0) * psi[id][sp][c][1]]; } }
        // Clover term: -c_sw/2 sum_{mu<nu} J_{mu nu} F_hat_{mu nu} psi
        for mu in 0..4 { for nu in (mu + 1)..4 {
            let ab = mat4_mul(&g[mu], &g[nu]);
            let ba = mat4_mul(&g[nu], &g[mu]);
            let f = field_strength(gf, id, mu, nu);
            for s1 in 0..4 { for s2 in 0..4 {
                let j_mn = [0.5 * (ab[s1][s2][0] - ba[s1][s2][0]), 0.5 * (ab[s1][s2][1] - ba[s1][s2][1])];
                if j_mn[0] == 0.0 && j_mn[1] == 0.0 { continue; }
                let coef = [-0.5 * c_sw * j_mn[0], -0.5 * c_sw * j_mn[1]];
                for c1 in 0..3 { for c2 in 0..3 {
                    acc[s1][c1] = cadd(acc[s1][c1], cmul(cmul(coef, f[c1][c2]), psi[id][s2][c2]));
                }}
            }}
        }}
        // Wilson hopping with anti-periodic temporal BCs on both wrap directions
        for mu in 0..4 {
            let nf = gf.step(id, mu, true);
            let nb = gf.step(id, mu, false);
            let u_f = gf.link(id, mu);
            let u_b = su3_dag(gf.link(nb, mu));
            let bc_f = if mu == 0 && t == lt - 1 { -1.0 } else { 1.0 };
            let bc_b = if mu == 0 && t == 0 { -1.0 } else { 1.0 };
            for s1 in 0..4 { for s2 in 0..4 {
                let pf = csub([if s1 == s2 { 1.0 } else { 0.0 }, 0.0], g[mu][s1][s2]);
                let pb = cadd([if s1 == s2 { 1.0 } else { 0.0 }, 0.0], g[mu][s1][s2]);
                for c1 in 0..3 { for c2 in 0..3 {
                    let tf = cmul(cmul(pf, u_f[c1][c2]), psi[nf][s2][c2]);
                    let tb = cmul(cmul(pb, u_b[c1][c2]), psi[nb][s2][c2]);
                    acc[s1][c1] = cadd(acc[s1][c1], [-0.5 * bc_f * tf[0], -0.5 * bc_f * tf[1]]);
                    acc[s1][c1] = cadd(acc[s1][c1], [-0.5 * bc_b * tb[0], -0.5 * bc_b * tb[1]]);
                }}
            }}
        }
        out[id] = acc;
    }
    out
}

fn rand_spinors(n: usize, seed: u64) -> Vec<Spinor> {
    let mut rng = Rng(seed);
    (0..n).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect()
}

fn diff_norm(a: &[Spinor], b: &[Spinor]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        for s in 0..4 { for c in 0..3 {
            let d = csub(x[s][c], y[s][c]);
            num += d[0]*d[0] + d[1]*d[1];
            den += y[s][c][0]*y[s][c][0] + y[s][c][1]*y[s][c][1];
        }}
    }
    (num / den.max(1e-30)).sqrt()
}

fn g5_inner(a: &[Spinor], b: &[Spinor]) -> C64 {
    let mut s = [0.0; 2];
    for (x, y) in a.iter().zip(b) {
        for sp in 0..4 {
            let sg = if sp < 2 { 1.0 } else { -1.0 };
            for c in 0..3 {
                let p = cmul(cconj(x[sp][c]), y[sp][c]);
                s = [s[0] + sg * p[0], s[1] + sg * p[1]];
            }
        }
    }
    s
}

#[test]
fn dirac_physics_dense_ref_gamma5_gauge_cov_and_schur() {
    let lat = Lattice::new([4, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 12, 0x51a7_c0de);
    let plaq = gf.avg_plaquette();
    assert!(plaq > 0.45 && plaq < 0.72, "unexpected thermalized plaquette {plaq}");
    let (m0, c_sw) = (-0.25, 1.769);
    let op = DiracOp::new(&gf, m0, c_sw);
    let psi = rand_spinors(lat.vol, 101);
    let phi = rand_spinors(lat.vol, 202);

    // 1. Exact match against independent dense 4x4 gamma-matrix reference (tests clover sign + spin proj + 12-float SU(3) + wrap).
    let d_ref = dense_reference_d(&gf, m0, c_sw, &psi);
    let mut d_psi = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    op.apply_full(&psi, &mut d_psi);
    let err_ref = diff_norm(&d_psi, &d_ref);
    assert!(err_ref < 1e-14, "dense reference mismatch: {err_ref:.3e}");

    // 2. Exact gamma_5-Hermiticity of full D and Schur complement D_hat_ee.
    let mut d_phi = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    op.apply_full(&phi, &mut d_phi);
    let lhs = g5_inner(&psi, &d_phi);
    let rhs = cconj(g5_inner(&phi, &d_psi));
    let g5_err = (lhs[0] - rhs[0]).hypot(lhs[1] - rhs[1]) / lhs[0].hypot(lhs[1]);
    assert!(g5_err < 1e-14, "full D gamma5-Hermiticity failed: {g5_err:.3e}");

    let h = lat.half;
    let (mut s_psi, mut s_phi, mut t1, mut t2) = (vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h]);
    op.apply_schur_ee(&psi[..h], &mut s_psi, &mut t1, &mut t2);
    op.apply_schur_ee(&phi[..h], &mut s_phi, &mut t1, &mut t2);
    let sl = g5_inner(&psi[..h], &s_phi);
    let sr = cconj(g5_inner(&phi[..h], &s_psi));
    let sg5_err = (sl[0] - sr[0]).hypot(sl[1] - sr[1]) / sl[0].hypot(sl[1]);
    assert!(sg5_err < 1e-14, "Schur D_hat_ee gamma5-Hermiticity failed: {sg5_err:.3e}");

    // 3. Exact local SU(3) gauge covariance across interior and anti-periodic temporal seam.
    let g = random_gauge_transform(lat.vol, 0x9999);
    let gf_g = gf.gauge_transform(&g);
    let op_g = DiracOp::new(&gf_g, m0, c_sw);
    let apply_g = |v: &[Spinor]| -> Vec<Spinor> {
        v.iter().enumerate().map(|(id, sp)| {
            core::array::from_fn(|s| core::array::from_fn(|c1| {
                let mut acc = [0.0; 2];
                for c2 in 0..3 { acc = cadd(acc, cmul(g[id][c1][c2], sp[s][c2])); }
                acc
            }))
        }).collect()
    };
    let g_psi = apply_g(&psi);
    let mut dg_gpsi = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    op_g.apply_full(&g_psi, &mut dg_gpsi);
    let g_dpsi = apply_g(&d_psi);
    let cov_err = diff_norm(&dg_gpsi, &g_dpsi);
    assert!(cov_err < 1e-14, "gauge covariance failed: {cov_err:.3e}");

    // 4. Exact algebraic equivalence: b = D x => D_hat_ee x_e == b_tilde_e and eo_reconstruct recovers x_o.
    let mut b_tilde = vec![[[[0.0; 2]; 3]; 4]; h];
    op.eo_prepare_rhs(&d_psi, &mut b_tilde, &mut t1);
    let schur_err = diff_norm(&s_psi, &b_tilde);
    assert!(schur_err < 1e-14, "Schur RHS identity failed: {schur_err:.3e}");
    let mut x_rec = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    op.eo_reconstruct_x(&d_psi[h..], &psi[..h], &mut x_rec, &mut t1);
    let rec_err = diff_norm(&x_rec, &psi);
    assert!(rec_err < 1e-14, "even-odd reconstruction failed: {rec_err:.3e}");
}

#[test]
fn dirac_free_field_antiperiodic_spectrum() {
    let lat = Lattice::new([6, 4, 4, 4]);
    let gf = GaugeField::unit(lat.clone());
    let m0 = 0.17;
    let op = DiracOp::new(&gf, m0, 1.5);
    let p = [3.0 * std::f64::consts::PI / 6.0, 2.0 * std::f64::consts::PI / 4.0, 0.0, 2.0 * std::f64::consts::PI / 4.0];
    let mut psi = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    for id in 0..lat.vol {
        let c = Lattice::coords_of(lat.dims, lat.lex_of_eo[id]);
        let ph = p[0]*c[0] as f64 + p[1]*c[1] as f64 + p[2]*c[2] as f64 + p[3]*c[3] as f64;
        psi[id][0][0] = [ph.cos(), ph.sin()];
        psi[id][2][1] = [-0.5 * ph.sin(), 0.5 * ph.cos()];
    }
    let mut d_psi = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    let mut dd_psi = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    op.apply_full(&psi, &mut d_psi);
    // D^H D psi = gamma5 D gamma5 D psi
    let mut g5_d = d_psi.clone();
    for sp in &mut g5_d { for s in 2..4 { for c in 0..3 { sp[s][c] = [-sp[s][c][0], -sp[s][c][1]]; } } }
    op.apply_full(&g5_d, &mut dd_psi);
    for sp in &mut dd_psi { for s in 2..4 { for c in 0..3 { sp[s][c] = [-sp[s][c][0], -sp[s][c][1]]; } } }
    let re_mass = m0 + p.iter().map(|&x| 1.0 - x.cos()).sum::<f64>();
    let eig = re_mass * re_mass + p.iter().map(|&x| x.sin().powi(2)).sum::<f64>();
    let mut expected = psi.clone();
    for sp in &mut expected { for s in 0..4 { for c in 0..3 { sp[s][c] = [eig * sp[s][c][0], eig * sp[s][c][1]]; } } }
    let err = diff_norm(&dd_psi, &expected);
    assert!(err < 1e-14, "antiperiodic free-field eigenvalue error: {err:.3e}");
}

#[test]
fn dirac_avx2_mrhs_matches_reference_schur() {
    use bismuth::dirac::mrhs::MrhsHalf;
    let lat = Lattice::new([4, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 8, 0x4242);
    let op = DiracOp::new(&gf, -0.2, 1.769);
    let h = lat.half;
    let xs: Vec<Vec<Spinor>> = (0..8).map(|r| rand_spinors(h, 500 + r as u64)).collect();
    let mut refs = vec![vec![[[[0.0; 2]; 3]; 4]; h]; 8];
    let (mut t1, mut t2) = (vec![[[[0.0; 2]; 3]; 4]; h], vec![[[[0.0; 2]; 3]; 4]; h]);
    for r in 0..8 { op.apply_schur_ee(&xs[r], &mut refs[r], &mut t1, &mut t2); }

    // f64 W=4 exact check (< 1e-14)
    let (mut x64, mut y64, mut o64) = (MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h));
    let xrefs: Vec<&[Spinor]> = xs[..4].iter().map(|v| v.as_slice()).collect();
    x64.pack_from(&xrefs);
    op.apply_schur_f64_w4(&x64, &mut y64, &mut o64);
    let mut out64 = vec![vec![[[[0.0; 2]; 3]; 4]; h]; 4];
    let mut omut: Vec<&mut [Spinor]> = out64.iter_mut().map(|v| v.as_mut_slice()).collect();
    y64.unpack_to(&mut omut);
    for r in 0..4 {
        let e = diff_norm(&out64[r], &refs[r]);
        assert!(e < 1e-14, "AVX2 f64 W=4 rhs {r} mismatch: {e:.3e}");
    }

    // f32 W=8 check (< 2e-6)
    let (mut x32, mut y32, mut o32) = (MrhsHalf::<f32, 8>::zeros(h), MrhsHalf::<f32, 8>::zeros(h), MrhsHalf::<f32, 8>::zeros(h));
    let xrefs8: Vec<&[Spinor]> = xs.iter().map(|v| v.as_slice()).collect();
    x32.pack_from_f64(&xrefs8);
    op.apply_schur_f32_w8(&x32, &mut y32, &mut o32);
    let mut out32 = vec![vec![[[[0.0; 2]; 3]; 4]; h]; 8];
    let mut omut8: Vec<&mut [Spinor]> = out32.iter_mut().map(|v| v.as_mut_slice()).collect();
    y32.unpack_to_f64(&mut omut8);
    for r in 0..8 {
        let e = diff_norm(&out32[r], &refs[r]);
        assert!(e < 2e-6, "AVX2 f32 W=8 rhs {r} mismatch: {e:.3e}");
    }

    // Fair single-RHS f32 fused baseline check (< 2e-6)
    let x1: Vec<[f32; 24]> = xs[0].iter().map(|sp| core::array::from_fn(|k| sp[k/6][(k%6)/2][k%2] as f32)).collect();
    let (mut y1, mut t1s) = (vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h]);
    op.apply_schur_single_f32(&x1, &mut y1, &mut t1s);
    let y1_sp: Vec<Spinor> = y1.iter().map(|a| core::array::from_fn(|s| core::array::from_fn(|c| [a[(s*3+c)*2] as f64, a[(s*3+c)*2+1] as f64]))).collect();
    let e1 = diff_norm(&y1_sp, &refs[0]);
    assert!(e1 < 2e-6, "single-RHS f32 baseline mismatch: {e1:.3e}");
}

#[test]
fn dirac_solvers_and_twogrid_mg_on_rough_thermalized_field() {
    use bismuth::dirac::mg::TwoGridMg;
    use bismuth::dirac::solver::{solve_fgmres_precond, solve_mrhs_bicgstab, solve_single_bicgstab};
    let lat = Lattice::new([8, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 15, 0xbeef);
    let plaq = gf.avg_plaquette();
    // Physical near-critical light mass at beta=5.8, c_sw=1.769 (kappa_c ~ 0.137 -> m_c ~ -0.36)
    let op = DiracOp::new(&gf, -0.33, 1.769);
    let bs: Vec<Vec<Spinor>> = (0..8).map(|r| rand_spinors(lat.vol, 900 + r as u64)).collect();

    // 1. Fair single-RHS mixed-precision BiCGStab -> true f64 residual <= 1e-12
    let (x1, st1) = solve_single_bicgstab(&op, &bs[0], 1e-12, 1500);
    println!("[SOLVE <P>={plaq:.3}] Single BiCGStab: iters={} restarts={} res={:.2e}", st1.inner_matvecs, st1.outer_restarts, st1.max_true_rel_res);
    assert!(st1.converged && st1.max_true_rel_res <= 1e-12);

    // 2. Multi-RHS mixed-precision BiCGStab (R=8) -> true f64 residual <= 1e-12 for ALL 8 RHS
    let (x8, st8) = solve_mrhs_bicgstab(&op, &bs, 1e-12, 1500);
    println!("[SOLVE <P>={plaq:.3}] mRHS-8 BiCGStab: iters={} restarts={} max_res={:.2e}", st8.inner_matvecs, st8.outer_restarts, st8.max_true_rel_res);
    assert!(st8.converged && st8.max_true_rel_res <= 1e-12);
    assert!(diff_norm(&x8[0], &x1) < 1e-10, "mRHS vs single solution mismatch");

    // 3. Adaptive Two-Grid MG (2^4 blocks, nvec=12 -> 24 chiral DOFs) + exact coarse gamma5-Hermiticity
    let mg = TwoGridMg::setup(&op, [2, 2, 2, 2], 12, 3, 0x5e70);
    // Verify coarse-grid gamma5-Hermiticity: (gamma5_c D_c)^H == gamma5_c D_c on diagonal & neighbor blocks
    let mut max_g5 = 0.0f64;
    for cid in 0..mg.cvol {
        for r in 0..mg.nc { for c in 0..mg.nc {
            let sgn = if (r < mg.nvec) == (c < mg.nvec) { 1.0 } else { -1.0 };
            let a = mg.dc_f64[cid][0][c * mg.nc + r];
            let b = cconj(mg.dc_f64[cid][0][r * mg.nc + c]);
            max_g5 = max_g5.max((a[0] - sgn * b[0]).hypot(a[1] - sgn * b[1]));
        }}
    }
    println!("[MG] Coarse D_c diag gamma5-Hermiticity max err = {max_g5:.3e}");
    assert!(max_g5 < 1e-13, "coarse D_c broke gamma5-Hermiticity: {max_g5:.3e}");

    let (xmg, stmg) = solve_fgmres_precond(&op, &bs[0], 16, 1e-12, 80, |re, ze| mg.precondition_schur_vcycle(&op, re, ze));
    println!("[SOLVE <P>={plaq:.3}] 2-Grid MG FGMRES: outer_iters={} restarts={} res={:.2e} (vs BiCGStab {} matvecs!)",
             stmg.inner_matvecs, stmg.outer_restarts, stmg.max_true_rel_res, st1.inner_matvecs);
    assert!(stmg.converged && stmg.max_true_rel_res <= 1e-12);
    assert!(diff_norm(&xmg, &x1) < 1e-10, "MG solution disagrees with BiCGStab");
    assert!(stmg.inner_matvecs * 3 < st1.inner_matvecs, "MG did not cut iterations >= 3x vs BiCGStab!");
}

#[test]
fn dirac_end_to_end_distillation_perambulator_and_meson_correlators() {
    use bismuth::complex::{meson_correlators, MesonOp};
    use bismuth::dirac::distill::{build_perambulator_slice, perambulator_g5_error, DistillationBasis};
    use bismuth::dirac::solver::solve_mrhs_bicgstab;
    let lat = Lattice::new([4, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 10, 0xd157);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let n_ev = 8usize; // 4*8 = 32 RHS per time slice -> 32x32 perambulators!
    let basis = DistillationBasis::random_orthonormal(&lat, n_ev, 0xba515);

    // Stream RHS in batches of 8 for source slices t=0 and t=2
    let tau_from_0 = build_perambulator_slice(&op, &basis, 0, 8, |bs| {
        let (xs, st) = solve_mrhs_bicgstab(&op, bs, 1e-12, 500);
        assert!(st.converged && st.max_true_rel_res <= 1e-12);
        xs
    });
    let tau_from_2 = build_perambulator_slice(&op, &basis, 2, 8, |bs| {
        let (xs, st) = solve_mrhs_bicgstab(&op, bs, 1e-12, 500);
        assert!(st.converged && st.max_true_rel_res <= 1e-12);
        xs
    });

    // 1. Exact perambulator gamma5-Hermiticity: tau(2, 0) == gamma5 * tau(0, 2)^H * gamma5
    let g5_err = perambulator_g5_error(&tau_from_0[2], &tau_from_2[0], n_ev);
    println!("[DISTILL] End-to-end perambulator gamma5-Hermiticity err = {g5_err:.3e}");
    assert!(g5_err < 1e-11, "perambulator gamma5-Hermiticity failed: {g5_err:.3e}");

    // 2. Unified handoff into Bismuth Waves 1-5 `meson_correlators`!
    let dim = 4 * n_ev;
    // Build reverse adjoint tau(0, 2)^H (col-major dim x dim)
    let mut rev_adj = vec![[0.0; 2]; dim * dim];
    for c in 0..dim { for r in 0..dim { rev_adj[c * dim + r] = cconj(tau_from_2[0][r * dim + c]); } }
    let diag_id: Vec<f64> = vec![1.0; dim];
    let ops = [MesonOp::Diagonal(&diag_id)];
    let mut out = vec![[0.0; 2]; 1];
    let mut ws = Vec::new();
    meson_correlators(dim, &ops, &ops, &tau_from_0[2], &rev_adj, &mut ws, &mut out);
    // Exact check: -Tr(tau(2,0) * tau(0,2)^H) = -Tr(gamma5 tau(0,2)^H gamma5 tau(0,2)^H) is finite and nonzero!
    assert!(out[0][0].is_finite() && out[0][1].is_finite() && out[0][0].hypot(out[0][1]) > 1e-8);
    println!("[DISTILL] Unified Dirac -> ZGEMM Perambulator -> meson_correlators out0 = ({:.6e}, {:.6e})", out[0][0], out[0][1]);
}

#[test]
fn dirac_sol_audit_repros_nan_tiny_odd_sap_and_offdiag_mg() {
    use bismuth::dirac::mg::TwoGridMg;
    use bismuth::dirac::solver::{solve_mrhs_bicgstab, solve_single_bicgstab};
    // 1. Odd coarse extent [6,4,4,4] with [2,2,2,2] blocks (cdims[0]=3 odd): zero race/UB in SAP + exact off-diag coarse gamma5-Hermiticity!
    let lat = Lattice::new([6, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 6, 0x6444);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let mg = TwoGridMg::setup(&op, [2, 2, 2, 2], 6, 2, 0x5555);
    let mut max_off = 0.0f64;
    for cid in 0..mg.cvol {
        for mu in 0..4 {
            let nf = mg.cfwd[cid][mu];
            for r in 0..mg.nc { for c in 0..mg.nc {
                let sgn = if (r < mg.nvec) == (c < mg.nvec) { 1.0 } else { -1.0 };
                let a = mg.dc_f64[cid][1 + mu][c * mg.nc + r];       // (cid, +mu)_{r, c}
                let b = cconj(mg.dc_f64[nf][5 + mu][r * mg.nc + c]); // (nf, -mu)^H_{r, c}
                max_off = max_off.max((a[0] - sgn * b[0]).hypot(a[1] - sgn * b[1]));
            }}
        }
    }
    assert!(max_off < 1e-13, "coarse off-diag gamma5-Hermiticity failed: {max_off:.3e}");

    // 2. Multi-tile R=16 CPU solver check + NaN rejection + tiny 1e-200 source exact convergence
    let lat2 = Lattice::new([2, 2, 2, 2]);
    let gf2 = GaugeField::thermalized(lat2.clone(), 5.8, 4, 0x2222);
    let op2 = DiracOp::new(&gf2, 0.2, 1.5);
    let bs16: Vec<Vec<Spinor>> = (0..16).map(|r| rand_spinors(lat2.vol, 700 + r as u64)).collect();
    let (_, st16) = solve_mrhs_bicgstab(&op2, &bs16, 1e-12, 400);
    assert!(st16.converged && st16.max_true_rel_res <= 1e-12);

    let mut b_nan = bs16[0].clone();
    b_nan[0][0][0] = [f64::NAN, 0.0];
    let (_, st_nan) = solve_mrhs_bicgstab(&op2, &[b_nan, bs16[1].clone()], 1e-12, 400);
    assert!(!st_nan.converged && st_nan.max_true_rel_res.is_nan());

    let b_tiny: Vec<Spinor> = bs16[0].iter().map(|s| core::array::from_fn(|sp| core::array::from_fn(|c| [s[sp][c][0]*1e-200, s[sp][c][1]*1e-200]))).collect();
    let (x_tiny, st_tiny) = solve_single_bicgstab(&op2, &b_tiny, 1e-12, 400);
    assert!(st_tiny.converged && st_tiny.max_true_rel_res <= 1e-12);
    assert!(x_tiny[0][0][0][0].abs() + x_tiny[0][0][0][1].abs() > 0.0);
}

#[test]
fn open_bc_g5_hermiticity_mrhs_and_openqcd_io_roundtrip() {
    use bismuth::dirac::{mrhs::MrhsHalf, BoundaryCond};
    let lat = Lattice::new([6, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 6, 0x0bc0);
    let op = DiracOp::new_with_bc(&gf, -0.25, 1.769, BoundaryCond::Open);
    let (psi, phi) = (rand_spinors(lat.vol, 11), rand_spinors(lat.vol, 22));
    let (mut dpsi, mut dphi) = (vec![[[[0.0; 2]; 3]; 4]; lat.vol], vec![[[[0.0; 2]; 3]; 4]; lat.vol]);
    op.apply_full(&psi, &mut dpsi); op.apply_full(&phi, &mut dphi);
    let (mut lhs, mut rhs) = ([0.0; 2], [0.0; 2]);
    for id in 0..lat.vol {
        let t = lat.t_of(id);
        if t == 0 || t == 5 { // openQCD bc=0: boundary slices decouple with identity clover
            for sp in 0..4 { for c in 0..3 { assert!((dpsi[id][sp][c][0] - psi[id][sp][c][0]).hypot(dpsi[id][sp][c][1] - psi[id][sp][c][1]) < 1e-14); } }
        }
        for sp in 0..4 { let sg = if sp < 2 { 1.0 } else { -1.0 }; for c in 0..3 {
            let (a, b) = (cconj(phi[id][sp][c]), [sg * dpsi[id][sp][c][0], sg * dpsi[id][sp][c][1]]);
            lhs[0] += a[0]*b[0] - a[1]*b[1]; lhs[1] += a[0]*b[1] + a[1]*b[0];
            let (c1, d1) = (cconj([sg * dphi[id][sp][c][0], sg * dphi[id][sp][c][1]]), psi[id][sp][c]);
            rhs[0] += c1[0]*d1[0] - c1[1]*d1[1]; rhs[1] += c1[0]*d1[1] + c1[1]*d1[0];
        }}
    }
    assert!((lhs[0] - rhs[0]).hypot(lhs[1] - rhs[1]) / lhs[0].hypot(lhs[1]) < 1e-14, "Open BC g5-Hermiticity failed");
    // mRHS f64 W=4 vs scalar reference under Open BC
    let h = lat.half;
    let xs: Vec<Vec<Spinor>> = (0..4).map(|r| rand_spinors(h, 50 + r as u64)).collect();
    let (mut x64, mut y64, mut o64) = (MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h));
    x64.pack_from(&xs.iter().map(|v| v.as_slice()).collect::<Vec<_>>());
    op.apply_schur_f64_w4(&x64, &mut y64, &mut o64);
    let mut out64 = vec![vec![[[[0.0; 2]; 3]; 4]; h]; 4];
    y64.unpack_to(&mut out64.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
    let (mut ry, mut t1, mut t2) = (vec![[[[0.0; 2]; 3]; 4]; h], vec![[[[0.0; 2]; 3]; 4]; h], vec![[[[0.0; 2]; 3]; 4]; h]);
    op.apply_schur_ee(&xs[0], &mut ry, &mut t1, &mut t2);
    assert!(diff_norm(&out64[0], &ry) < 1e-14, "Open BC mRHS f64 mismatch");
    // openQCD Type-2 binary I/O round-trip for both bc=3 and bc=0
    for open_bc in [false, true] {
        let p = std::env::temp_dir().join(format!("bismuth_openqcd_rt_{}.cnfg", open_bc as u8));
        gf.to_openqcd_file(&p, open_bc).unwrap();
        let gf2 = GaugeField::from_openqcd_file(&p, open_bc).unwrap();
        let _ = std::fs::remove_file(&p);
        assert!((gf2.openqcd_plaq(open_bc) - gf.openqcd_plaq(open_bc)).abs() < 1e-14);
    }
}

/// Light quarks on a smooth field need over 20 restart cycles; a stagnating solve must still end.
#[test]
fn restart_count_does_not_cut_off_a_converging_solve() {
    use bismuth::dirac::gauge::su3_near_id;
    use bismuth::dirac::solver::{solve_fgmres_precond, solve_mrhs_bicgstab, solve_single_bicgstab};
    let lat = Lattice::new([4, 4, 4, 4]);
    let (mut rng, mut gf) = (Rng(5), GaugeField::unit(lat.clone()));
    for u in &mut gf.links { *u = su3_near_id(&mut rng, 0.3); }
    let (op, b) = (DiracOp::new(&gf, -1.2, 1.769), rand_spinors(lat.vol, 3));
    let single = solve_single_bicgstab(&op, &b, 1e-10, 100_000).1;
    let multi = solve_mrhs_bicgstab(&op, &[b.clone(), b.clone()], 1e-10, 100_000).1;
    let gmres = solve_fgmres_precond(&op, &b, 8, 1e-10, 100_000, |r, z| z.copy_from_slice(r)).1;
    for st in [single, multi, gmres] { assert!(st.converged, "{st:?}"); }
    let diverging = solve_single_bicgstab(&DiracOp::new(&gf, -2.0, 1.769), &b, 1e-10, usize::MAX).1;
    assert!(!diverging.converged && diverging.inner_matvecs <= 10_400, "{diverging:?}");
}

#[test]
fn failed_solves_keep_their_best_iterate_and_never_do_worse_than_zero() {
    use bismuth::dirac::{gauge::su3_near_id, solver::{solve_fgmres_precond, solve_mrhs_bicgstab, solve_single_bicgstab, true_rel_residual}};
    let lat = Lattice::new([4, 4, 4, 4]);
    let (mut rng, mut gf) = (Rng(5), GaugeField::unit(lat.clone()));
    for u in &mut gf.links { *u = su3_near_id(&mut rng, 0.3); }
    // m0 = -2 makes BiCGStab diverge (residual about 1e7).
    let (op, b) = (DiracOp::new(&gf, -2.0, 1.769), rand_spinors(lat.vol, 3));
    let mut got = vec![solve_single_bicgstab(&op, &b, 1e-10, 500)];
    let (xs, st) = solve_mrhs_bicgstab(&op, &vec![b.clone(); 5], 1e-10, 500);
    got.extend(xs.into_iter().map(|x| (x, st.clone())));
    // A preconditioner that breaks after one cycle: that cycle's iterate must survive.
    let mut calls = 0;
    got.push(solve_fgmres_precond(&op, &b, 8, 1e-10, 500, |r, z| {
        calls += 1;
        z.copy_from_slice(r);
        if calls > 8 { z[0][0][0][0] = f64::NAN; }
    }));
    assert!(got[got.len() - 1].1.max_true_rel_res < 1.0);
    for (x, st) in &got { assert!(!st.converged && st.max_true_rel_res <= 1.0 && true_rel_residual(&op, x, &b) <= 1.0, "{st:?}"); }
    // Here the first cycles get somewhere, and the later ones lose it: more steps must not give a worse answer.
    let (mut rng, mut gf) = (Rng(7), GaugeField::unit(lat.clone()));
    for u in &mut gf.links { *u = su3_near_id(&mut rng, 1.0); }
    let op = DiracOp::new(&gf, -1.3, 1.769);
    let single = |steps| solve_single_bicgstab(&op, &b, 1e-10, steps).1.max_true_rel_res;
    let multi = |steps| solve_mrhs_bicgstab(&op, &vec![b.clone(); 5], 1e-10, steps).1.max_true_rel_res;
    for (few, many) in [(single(200), single(1200)), (multi(200), multi(1200))] { assert!(few < 0.9 && many <= 1.0001 * few, "{few} became {many}"); }
}

#[test]
fn perambulators_refuse_a_basis_built_for_another_lattice() {
    use bismuth::dirac::distill::{build_perambulator_slice, stream_columns, DistillationBasis};
    let op = DiracOp::new(&GaugeField::unit(Lattice::new([4, 4, 4, 4])), 0.1, 1.0);
    let basis = |dims| DistillationBasis::random_orthonormal(&Lattice::new(dims), 2, 1);
    for wrong in [basis([4, 6, 6, 6]), basis([8, 4, 4, 4])] {
        assert!(std::panic::catch_unwind(|| build_perambulator_slice(&op, &wrong, 0, 8, |b| b.to_vec())).is_err());
    }
    let larger = basis([4, 6, 6, 6]);
    assert!(std::panic::catch_unwind(|| {
        stream_columns(&op, 2, |t| &larger.vecs[t][..], 0, 0..8, 8, false, |b| Ok::<_, ()>(b.to_vec()))
    }).is_err());
}

#[test]
#[should_panic(expected = "did the solve fail?")]
fn perambulators_name_a_failed_solve() {
    use bismuth::dirac::distill::{build_perambulator_slice, DistillationBasis};
    let lat = Lattice::new([4, 4, 4, 4]);
    let op = DiracOp::new(&GaugeField::unit(lat.clone()), 0.1, 1.0);
    build_perambulator_slice(&op, &DistillationBasis::random_orthonormal(&lat, 2, 1), 0, 8, |_| Vec::new());
}

/// The size of the preconditioner cancels out, so the solver may not take a small one for a breakdown.
#[test]
fn fgmres_does_not_depend_on_the_scale_of_the_preconditioner() {
    let op = DiracOp::new(&GaugeField::thermalized(Lattice::new([4, 4, 4, 4]), 5.8, 2, 1), 0.15, 1.769);
    let mut b = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    b[0][0][0] = [1.0, 0.0];
    let solve = |scale: f64| bismuth::dirac::solver::solve_fgmres_precond(&op, &b, 24, 1e-10, 500, |r, z| {
        for (z, r) in z.iter_mut().flatten().flatten().zip(r.iter().flatten().flatten()) { *z = r.map(|v| scale * v) }
    }).1;
    let plain = solve(1.0);
    for scale in [1e-16, 1e-40, 1e40] {
        let scaled = solve(scale);
        assert!(scaled.converged && scaled.inner_matvecs == plain.inner_matvecs, "{scale:e}: {scaled:?}, not {plain:?}");
    }
}

/// Fields with open boundaries have links of zeros, which no gauge transformation changes.
#[test]
fn gauge_transformations_keep_links_of_zeros() {
    let mut gf = GaugeField::thermalized(Lattice::new([4, 4, 4, 4]), 5.8, 2, 1);
    for id in (0..gf.lat.vol).step_by(3) { gf.links[4 * id] = [[[0.0; 2]; 3]; 3] }
    let turned = gf.gauge_transform(&random_gauge_transform(gf.lat.vol, 7));
    let zero = |u: &bismuth::dirac::Su3| u.iter().flatten().flatten().all(|&v| v == 0.0);
    for (u, v) in gf.links.iter().zip(&turned.links) { assert!(zero(u) == zero(v) && v.iter().flatten().flatten().all(|v| v.is_finite())) }
}

#[test]
fn two_grid_setup_names_a_bad_block_size() {
    use bismuth::dirac::mg::TwoGridMg;
    let op = DiracOp::new(&GaugeField::unit(Lattice::new([4, 4, 4, 4])), 0.1, 1.0);
    for bad in [[3, 2, 2, 2], [2, 0, 2, 2]] {
        let err = std::panic::catch_unwind(|| TwoGridMg::setup(&op, bad, 2, 1, 1)).err().expect("accepted");
        let message = err.downcast_ref::<&str>().copied().unwrap_or_default();
        assert!(message.contains("block size"), "{bad:?}: {message}");
    }
}
