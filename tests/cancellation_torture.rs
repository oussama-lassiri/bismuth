use bismuth::complex::{meson_correlators, MesonOp};

fn givens_unitary(h: usize, complex: bool) -> Vec<[f64; 2]> {
    let mut u = vec![[0.0; 2]; h * h];
    for i in 0..h { u[i + h * i] = [1.0, 0.0]; }
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / ((1u64 << 53) as f64) };
    for k in 0..h * 3 {
        let (p, q) = (k % h, (k * 7 + 3) % h);
        if p == q { continue; }
        let (th, ph) = (next() * std::f64::consts::TAU, if complex { next() * std::f64::consts::TAU } else { 0.0 });
        let (c, sn, cp, sp) = (th.cos(), th.sin(), ph.cos(), ph.sin());
        for col in 0..h {
            let (a, b) = (u[p + h * col], u[q + h * col]);
            let pb = [b[0] * cp - b[1] * sp, b[0] * sp + b[1] * cp];
            let pa = [a[0] * cp + a[1] * sp, a[1] * cp - a[0] * sp];
            u[p + h * col] = [c * a[0] + sn * pb[0], c * a[1] + sn * pb[1]];
            u[q + h * col] = [-sn * pa[0] + c * b[0], -sn * pa[1] + c * b[1]];
        }
    }
    u
}

fn conj_sim(h: usize, u: &[[f64; 2]], d: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut m = vec![[0.0; 2]; h * h];
    for j in 0..h { for i in 0..h {
        let mut acc = [0.0; 2];
        for k in 0..h {
            let (uk, dk, vk) = (u[i + h * k], d[k], [u[j + h * k][0], -u[j + h * k][1]]);
            let ud = [uk[0] * dk[0] - uk[1] * dk[1], uk[0] * dk[1] + uk[1] * dk[0]];
            acc[0] += ud[0] * vk[0] - ud[1] * vk[1];
            acc[1] += ud[0] * vk[1] + ud[1] * vk[0];
        }
        m[i + h * j] = acc;
    } }
    m
}

#[test]
fn cancellation_all_op_pairs_at_2p60_on_general_and_compact_paths() {
    use MesonOp::{Cross, Diagonal, Paired};
    let big = 2f64.powi(60);
    for n in [66usize, 130, 600] { // general path, odd-h compact (h=65), large non-multiple-of-8 fast path (h=300)
        let (h, im_val) = (n / 2, 0.5 / (n / 2) as f64);
        let (mut f, mut r) = (vec![[0.0; 2]; n * n], vec![[0.0; 2]; n * n]);
        for i in 0..n { r[i + n * i] = [1.0, 0.0]; }
        for i in 0..h {
            let sgn = if i % 2 == 0 { 1.0 } else { -1.0 };
            f[i + n * i] = [sgn * big, im_val];
            f[(h + i) + n * (h + i)] = [-sgn * big, im_val];
            f[i + n * (h + i)] = [sgn * big, im_val];
            f[(h + i) + n * i] = [-sgn * big, -im_val];
        }
        let d_ones = vec![1.0; n];
        let mut id = vec![[0.0; 2]; h * h];
        for i in 0..h { id[i + h * i] = [1.0, 0.0]; }
        let mk_bank = || (0..4).map(|_| Diagonal(&d_ones))
            .chain((0..3).map(|_| Paired(&id))).chain((0..3).map(|_| Cross(&id))).collect::<Vec<_>>();
        let (sink, source) = (mk_bank(), mk_bank());
        let (mut work, mut out) = (vec![], vec![[0.0; 2]; sink.len() * source.len()]);
        meson_correlators(n, &sink, &source, &f, &r, &mut work, &mut out);
        for j in 0..source.len() { for i in 0..sink.len() {
            let want_im: f64 = match (i >= 7, j >= 7) { (false, false) => -1.0, (true, true) => 1.0, _ => continue };
            let got = out[i + sink.len() * j];
            assert!((got[1] - want_im).abs() < 1e-11, "n={n} ({i},{j}): got {got:?}, want_im={want_im}");
        } }
        meson_correlators(n, &sink, &source, &r, &f, &mut work, &mut out); // reverse direction
        assert!((out[0][1] + 1.0).abs() < 1e-11 && (out[4 + sink.len() * 4][1] + 1.0).abs() < 1e-11, "rev n={n}");
    }
}

#[test]
fn cancellation_rotated_orthogonal_and_complex_unitary_1e12() {
    use MesonOp::{Diagonal, Paired};
    let (n, h, scale) = (130, 65, 1e12);
    for complex in [false, true] {
        let u = givens_unitary(h, complex);
        let eig_f: Vec<[f64; 2]> = (0..h).map(|i| [if i == 0 { scale } else if i == 1 { -scale } else { 0.0 }, 0.5 / h as f64]).collect();
        let fb = conj_sim(h, &u, &eig_f);
        let (mut f, mut r) = (vec![[0.0; 2]; n * n], vec![[0.0; 2]; n * n]);
        for j in 0..h { for i in 0..h { f[i + n * j] = fb[i + h * j]; f[(h + i) + n * (h + j)] = fb[i + h * j]; } }
        for i in 0..n { r[i + n * i] = [1.0, 0.0]; }
        let eig_op: Vec<[f64; 2]> = (0..h).map(|i| [if i < 2 { 1.0 } else { 1.0 + (i % 5) as f64 }, 0.0]).collect();
        let hop = conj_sim(h, &u, &eig_op); // genuinely dense non-diagonal operator U * diag(eig_op) * U^*
        let d_ones = vec![1.0; n];
        let mk = || (0..4).map(|_| Diagonal(&d_ones)).chain((0..5).map(|_| Paired(&hop))).collect::<Vec<_>>();
        let (sink, source) = (mk(), mk());
        let (mut work, mut out) = (vec![], vec![[0.0; 2]; sink.len() * source.len()]);
        meson_correlators(n, &sink, &source, &f, &r, &mut work, &mut out);
        let s1: f64 = eig_op.iter().map(|e| e[0]).sum::<f64>() / h as f64;
        let s2: f64 = eig_op.iter().map(|e| e[0] * e[0]).sum::<f64>() / h as f64;
        let tol = if complex { 1e-2 } else { 1e-10 };
        for (idx, want_im) in [(0, -1.0), (4, -s1), (4 * sink.len(), -s1), (4 + 4 * sink.len(), -s2)] {
            assert!((out[idx][1] - want_im).abs() < tol, "complex={complex} idx={idx}: got {:?}, want={want_im}", out[idx]);
        }
    }
}

#[test]
fn cancellation_cross_chunk_real_and_imag() {
    use MesonOp::Diagonal;
    let (n, big) = (130, 1e12);
    let (mut f, mut r) = (vec![[0.0; 2]; n * n], vec![[0.0; 2]; n * n]);
    f[0] = [big, big]; r[0] = [1.0, 0.0];
    let (k1, k2) = (4100, 9000);
    f[k1] = [-big, -big]; r[k1 % n * n + k1 / n] = [1.0, 0.0];
    f[k2] = [-2.5, 3.25]; r[k2 % n * n + k2 / n] = [1.0, 0.0];
    let d = vec![1.0; n];
    let (mut work, mut out) = (vec![], vec![[0.0; 2]; 1]);
    meson_correlators(n, &[Diagonal(&d)], &[Diagonal(&d)], &f, &r, &mut work, &mut out);
    assert!((out[0][0] - 2.5).abs() < 1e-11 && (out[0][1] + 3.25).abs() < 1e-11, "got {:?}", out[0]);
}

/// A trace whose terms overflow is infinite, as in a plain sum, and not NaN.
#[test]
fn overflowing_terms_give_an_infinite_trace() {
    let (one, mut out) = ([1.0, 1.0], [[0.0; 2]]);
    for (value, want) in [(1e200, f64::NEG_INFINITY), (1e150, -2.0 * (1e150 * 1e150))] {
        let f = [[value, 0.0], [0.0; 2], [0.0; 2], [value, 0.0]];
        meson_correlators(2, &[MesonOp::Diagonal(&one)], &[MesonOp::Diagonal(&one)], &f, &f, &mut Vec::new(), &mut out);
        assert_eq!(out[0][0], want);
    }
}

#[test]
fn audit_repros_balanced_maxima_fold_overflow_and_subnormal() {
    use MesonOp::{Diagonal, Paired};
    // 1. Sol CRITICAL #4: balanced maxima H[0,0]=2^60+i, H[1,0]=i*2^60 on both compact fast path and general path
    let (n, h, big) = (128, 64, 2f64.powi(60));
    let (mut f, mut r, mut hm, d) = (vec![[0.0; 2]; n * n], vec![[0.0; 2]; n * n], vec![[0.0; 2]; h * h], vec![1.0; n]);
    f[0] = [1.0, 0.0]; r[0] = [1.0, 0.0]; hm[0] = [big, 1.0]; hm[1] = [0.0, big];
    let bank: Vec<_> = (0..4).map(|_| Diagonal(&d)).chain((0..5).map(|_| Paired(&hm))).collect();
    let (mut work, mut out) = (vec![], vec![[0.0; 2]; 81]);
    meson_correlators(n, &bank, &bank, &f, &r, &mut work, &mut out);
    assert_eq!(out[4], [-big, -1.0], "compact balanced-maxima: {:?}", out[4]);
    let mut out1 = [[0.0; 2]];
    meson_correlators(n, &[Paired(&hm)], &[Diagonal(&d)], &f, &r, &mut work, &mut out1);
    assert_eq!(out1[0], [-big, -1.0], "general balanced-maxima: {:?}", out1[0]);
    // 2. Sol CRITICAL #6: +1e308 + 1e308 - 1e308 across chunks must stay finite (-1e308), never NaN
    let (n2, d2) = (92, vec![1.0; 92]);
    let (mut f2, mut r2) = (vec![[0.0; 2]; n2 * n2], vec![[0.0; 2]; n2 * n2]);
    for (idx, v) in [(0usize, 1e308), (4096, 1e308), (8192, -1e308)] { f2[idx] = [v, 0.0]; r2[idx % n2 * n2 + idx / n2] = [1.0, 0.0]; }
    meson_correlators(n2, &[Diagonal(&d2)], &[Diagonal(&d2)], &f2, &r2, &mut work, &mut out1);
    assert_eq!(out1[0][0], -1e308, "fold overflow: {:?}", out1[0]);
    // 3. Sol NUMERICS: subnormal 2^-538 * 2^-537 underflowing bound * 1e-11
    let (f3, r3) = (vec![[2f64.powi(-538), 0.0], [0.0; 2], [0.0; 2], [2f64.powi(-538), 0.0]],
                    vec![[2f64.powi(-537), 0.0], [0.0; 2], [0.0; 2], [2f64.powi(-537), 0.0]]);
    meson_correlators(2, &[Diagonal(&[1.0, 1.0])], &[Diagonal(&[1.0, 1.0])], &f3, &r3, &mut work, &mut out1);
    // The smallest subnormal, 2^-1074. `2f64.powi(-1074)` is not it in a debug build: without constant folding
    // it is computed as 1 / 2^1074, the power overflows to infinity and the expected value becomes zero.
    assert_eq!(out1[0][0], -f64::from_bits(1), "subnormal underflow: {:?}", out1[0]);
}
