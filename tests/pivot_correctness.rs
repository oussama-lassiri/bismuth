//! getrf_full_piv (rook P A Q = L U) and zgetrf / zgetrs / zgetri against independent naive products: normwise
//! bounds, pivot ranges, exact rank deficiency, minimal slice lengths, and NaN padding left bit-for-bit intact.
use bismuth::{getrf_full_piv, zgetrf, zgetri, zgetrs, CTranspose::*};
type C = [f64; 2];
fn rnd(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}
fn mul(a: C, b: C) -> C { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }
fn add(a: C, b: C) -> C { [a[0] + b[0], a[1] + b[1]] }
fn sub(a: C, b: C) -> C { [a[0] - b[0], a[1] - b[1]] }
fn abs(a: C) -> f64 { a[0].hypot(a[1]) }
/// Infinity norm (max row sum) of the `r x c` matrix of magnitudes `f(i, j)`.
fn ninf(r: usize, c: usize, f: impl Fn(usize, usize) -> f64) -> f64 {
    (0..r).map(|i| (0..c).map(|j| f(i, j)).sum::<f64>())
        .inspect(|s| assert!(s.is_finite(), "non-finite row sum")).fold(0.0, f64::max)
}
fn pad_same(new: &[C], old: &[C], ld: usize, rows: usize) -> bool {
    new.iter().zip(old).enumerate().all(|(x, (p, q))| x % ld < rows || p.map(f64::to_bits) == q.map(f64::to_bits))
}
/// One rook case: `A` random except zero rows (`zr`) and an optional zero first column; expects `want`.
fn rook(n: usize, lda: usize, zr: impl Fn(usize) -> bool, zc0: bool, want: Result<(), usize>, s: &mut u64) {
    let len = lda * (n - 1) + n;
    let a0: Vec<f64> = (0..len).map(|x| { let (i, j) = (x % lda, x / lda);
        if i >= n { f64::NAN } else if zr(i) || (zc0 && j == 0) { 0.0 } else { rnd(s) } }).collect();
    let (mut a, mut ip, mut jp) = (a0.clone(), vec![usize::MAX; n], vec![usize::MAX; n]);
    assert_eq!(getrf_full_piv(n, &mut a, lda, &mut ip, &mut jp), want, "n={n} lda={lda}");
    let k = want.err().unwrap_or(n);
    assert!((0..len).all(|x| x % lda < n || a[x].to_bits() == a0[x].to_bits()), "padding n={n} lda={lda}");
    let mut p = a0.clone(); // P A Q, replaying the recorded swaps
    for t in 0..n {
        assert!((t..n).contains(&ip[t]) && (t..n).contains(&jp[t]), "pivot range n={n} t={t}");
        assert!(t < k || (ip[t] == t && jp[t] == t), "rank-deficient tail pivots n={n} t={t}");
        for j in 0..n { p.swap(j * lda + t, j * lda + ip[t]) }
        for i in 0..n { p.swap(t * lda + i, jp[t] * lda + i) }
    }
    if n > 6 { assert!((0..k).any(|t| ip[t] != t) && (0..k).any(|t| jp[t] != t), "trivial pivots n={n}") }
    let g = |i: usize, j: usize| a[j * lda + i];
    for i in 0..n { for j in 0..n {
        assert!(g(i, j).is_finite(), "non-finite n={n}");
        assert!(i < k || j < k || g(i, j) == 0.0, "trailing block not zero n={n}");
        assert!(i <= j || g(i, j).abs() <= 1.0, "L entry > 1: pivot not column max n={n}");
        assert!(j <= i || i >= k || g(i, j).abs() <= g(i, i).abs(), "U entry > pivot: not row max n={n}");
    } }
    let lu = |i: usize, j: usize| (0..=i.min(j)).map(|t| if t == i { g(t, j) } else { g(i, t) * g(t, j) }).sum::<f64>();
    let (err, an) = (ninf(n, n, |i, j| (p[j * lda + i] - lu(i, j)).abs()), ninf(n, n, |i, j| a0[j * lda + i].abs()));
    assert!(err <= 50.0 * n as f64 * f64::EPSILON * an, "n={n} lda={lda}: |PAQ-LU| {err:e} vs |A| {an:e}");
}
#[test]
fn rook_pivots() {
    let s = &mut 0x5eed;
    for n in [1, 2, 3, 7, 31, 32, 33, 64, 65, 129, 257] { for lda in [n, n + 3] { rook(n, lda, |_| false, false, Ok(()), s) } }
    rook(33, 34, |_| false, true, Err(32), s); // zero first column: falls through, fails only at the last step
    rook(37, 40, |i| i % 3 == 0, true, Err(24), s); // 24 nonzero rows, zero first column too
    rook(65, 65, |i| i % 2 == 0, false, Err(32), s); // rank exactly one block
    rook(129, 131, |i| i % 4 != 0, true, Err(33), s); // rank one past a block boundary
    rook(5, 7, |_| true, false, Err(0), s);
}
/// One complex case: random `A` (column `zc` zero if set) at `lda`, factor, then solve and invert when nonsingular.
fn cz(n: usize, lda: usize, zc: Option<usize>, s: &mut u64) {
    let a0: Vec<C> = (0..lda * (n - 1) + n).map(|x| if x % lda >= n { [f64::NAN; 2] }
        else if Some(x / lda) == zc { [0.0; 2] } else { [rnd(s), rnd(s)] }).collect();
    let (mut a, mut ip) = (a0.clone(), vec![usize::MAX; n]);
    let r = zgetrf(n, n, &mut a, lda, &mut ip);
    assert_eq!(r, zc.map_or(Ok(()), Err), "n={n}");
    assert!(pad_same(&a, &a0, lda, n), "zgetrf padding n={n} lda={lda}");
    let (bound, an) = (1e-12 * (n as f64).sqrt(), ninf(n, n, |i, j| abs(a0[i + j * lda])));
    let mut p = a0.clone(); // P^T A, replaying the row swaps
    for t in 0..n { assert!((t..n).contains(&ip[t]), "pivot range n={n}"); for j in 0..n { p.swap(t + j * lda, ip[t] + j * lda) } }
    if n > 6 { assert!(ip.iter().enumerate().any(|(t, &q)| q != t), "trivial pivots n={n}") }
    let g = |i: usize, j: usize| a[i + j * lda];
    for i in 0..n { for j in 0..n { assert!(g(i, j)[0].is_finite() && g(i, j)[1].is_finite() && (i <= j || abs(g(i, j)) <= 1.4143), "L: |l| > sqrt 2 n={n}") } }
    let lu = |i: usize, j: usize| (0..=i.min(j)).fold([0.0; 2], |s, t| add(s, if t == i { g(t, j) } else { mul(g(i, t), g(t, j)) }));
    let err = ninf(n, n, |i, j| abs(sub(p[i + j * lda], lu(i, j))));
    assert!(err <= bound * an, "n={n} lda={lda}: |PA-LU| {err:e} vs |A| {an:e}");
    if zc.is_some() { let f = a.clone(); assert_eq!(zgetri(n, &mut a, lda, &ip), r); assert!(pad_same(&a, &f, 1, 0), "singular zgetri wrote A"); return }
    for (tr, nrhs) in [(NoTrans, 1), (NoTrans, 5), (Trans, 1), (Trans, 5), (ConjTrans, 1), (ConjTrans, 5)] {
        let ldb = n + 1;
        let b0: Vec<C> = (0..ldb * (nrhs - 1) + n).map(|x| if x % ldb >= n { [f64::NAN; 2] } else { [rnd(s), rnd(s)] }).collect();
        let mut x = b0.clone();
        zgetrs(tr, n, nrhs, &a, lda, &ip, &mut x, ldb);
        let op = |i: usize, j: usize| match tr { NoTrans => a0[i + j * lda], Trans => a0[j + i * lda], ConjTrans => { let v = a0[j + i * lda]; [v[0], -v[1]] } };
        let res = ninf(n, nrhs, |i, c| abs(sub((0..n).fold([0.0; 2], |s, j| add(s, mul(op(i, j), x[j + c * ldb]))), b0[i + c * ldb])));
        let xn = ninf(n, nrhs, |i, c| abs(x[i + c * ldb]));
        assert!(xn.is_finite() && xn > 0.0 && res <= bound * an * xn, "{tr:?} n={n} nrhs={nrhs}: res {res:e} |X| {xn:e}");
        assert!(pad_same(&x, &b0, ldb, n), "zgetrs B padding {tr:?} n={n}");
    }
    zgetri(n, &mut a, lda, &ip).unwrap();
    assert!(pad_same(&a, &a0, lda, n), "zgetri padding n={n}");
    let xn = ninf(n, n, |i, j| abs(a[i + j * lda]));
    let res = ninf(n, n, |i, j| abs(sub((0..n).fold([0.0; 2], |s, k| add(s, mul(a0[i + k * lda], a[k + j * lda]))), [(i == j) as u8 as f64, 0.0])));
    assert!(xn.is_finite() && res <= bound * an * xn, "zgetri n={n}: |A X - I| {res:e} |X| {xn:e}");
}
#[test]
fn parallel_pivot_strips_with_short_final_columns() {
    // At 769, the first 737² by 32 rook update and the 769 by 192 inverse
    // panel both qualify for parallel work. The last row strip has length 1.
    let mut seed = 0xc07db10c;
    rook(769, 772, |_| false, false, Ok(()), &mut seed);
    cz(769, 774, None, &mut seed);
}

#[test]
fn complex_factors_and_inverse() {
    let s = &mut 0xc0ffee;
    for n in [1, 2, 3, 9, 17, 33, 65, 129, 257] { for lda in [n, n + 2] { cz(n, lda, None, s) } }
    cz(513, 516, None, s); // Eight-column right solves and a one-row final worker strip.
    cz(17, 19, Some(5), s); // singular: exact zero pivot at column 5, zgetri leaves A unchanged
    cz(65, 65, Some(64), s);
}

/// Check PAx = L(Ux) for tall and wide factors across multiple panel boundaries.
/// Dense probes cover every column. Unit vectors isolate the split and final columns.
#[test]
fn rectangular_complex_panels() {
    let seed = &mut 0xa115eed;
    for (m, n, pad, zero) in [(889, 793, 5, None), (803, 917, 0, None), (575, 609, 3, Some(281))] {
        let (k, ld) = (m.min(n), m + pad);
        let a: Vec<C> = (0..(n - 1) * ld + m).map(|p| if p % ld >= m { [f64::NAN; 2] }
            else if Some(p / ld) == zero { [0.; 2] } else { [rnd(seed), rnd(seed)] }).collect();
        let (mut lu, mut piv) = (a.clone(), vec![usize::MAX; k]);
        assert_eq!(zgetrf(m, n, &mut lu, ld, &mut piv), zero.map_or(Ok(()), Err));
        assert!(pad_same(&lu, &a, ld, m));
        let norm = ninf(m, n, |i,j| abs(a[i + j*ld]));
        for unit in [None, None, Some(256), Some(384), Some(n - 1)] {
            let x: Vec<_> = (0..n).map(|j| unit.map_or_else(|| [rnd(seed), rnd(seed)], |q| [(j == q) as u8 as f64, 0.])).collect();
            let dot = |v: &[C], i: usize, first: usize| (first..n).fold([0.; 2], |s,j| add(s, mul(v[i + j*ld], x[j])));
            let mut px: Vec<_> = (0..m).map(|i| dot(&a, i, 0)).collect();
            for (i,&j) in piv.iter().enumerate() { assert!((i..m).contains(&j)); px.swap(i,j); }
            let ux: Vec<_> = (0..k).map(|i| dot(&lu, i, i)).collect();
            let limit = 1e-12 * (k as f64).sqrt() * norm * x.iter().map(|&v| abs(v)).fold(0., f64::max);
            for i in 0..m {
                let v = (0..k.min(i)).fold(if i < k { ux[i] } else { [0.; 2] }, |s,j| add(s, mul(lu[i+j*ld], ux[j])));
                assert!(abs(sub(px[i], v)) <= limit, "{m} by {n} row {i}, probe {unit:?}");
            }
        }
    }
}
