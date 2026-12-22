//! Sparse matrices: construction, products and the one-call solver against plain loops.
use bismuth::dirac::gauge::Rng;
use bismuth::iterative::{cg, residuals, Precond, Settings};
use bismuth::sparse::{Csr, Method};
type Z = [f64; 2];
const SET: Settings = Settings { tol: 1e-10, max_steps: 4000, whole: false };

fn numbers(n: usize, seed: u64) -> Vec<f64> { let mut r = Rng(seed + 1); (0..n).map(|_| r.sym()).collect() }
/// `-u'' - v'' + wind u'` on an m x m grid; symmetric without wind.
fn grid(m: usize, wind: f64) -> Csr<f64> {
    let mut e = Vec::new();
    for i in 0..m * m {
        e.push((i, i, 4.0));
        if i % m > 0 { e.push((i, i - 1, -1.0 - wind)) }
        if i % m + 1 < m { e.push((i, i + 1, -1.0 + wind)) }
        if i >= m { e.push((i, i - m, -1.0)) }
        if i + m < m * m { e.push((i, i + m, -1.0)) }
    }
    e.reverse();
    Csr::from_entries(m * m, m * m, &e).unwrap()
}
/// Relative residual from a plain loop that shares no code with the library.
fn check(a: &Csr<f64>, b: &[f64], x: &[f64]) -> f64 {
    let r: f64 = (0..b.len()).map(|i| (b[i] - a.row(i).map(|(j, v)| v * x[j]).sum::<f64>()).powi(2)).sum();
    (r / b.iter().map(|v| v * v).sum::<f64>()).sqrt()
}

#[test]
fn products_match_plain_loops_for_any_number_of_vectors() {
    let (rows, cols) = (301, 173);
    let pick = numbers(6000, 7);
    let at = |v: f64, n: usize| ((v + 1.0) / 2.0 * n as f64) as usize % n;
    let e: Vec<_> = pick.chunks(4).map(|p| (at(p[0], rows) / 3 * 3, at(p[1], cols), [p[2], p[3]])).collect(); // two of three rows empty
    let (z, d) = (Csr::from_complex_entries(rows, cols, &e).unwrap(),
        Csr::from_entries(rows, cols, &e.iter().map(|e| (e.0, e.1, e.2[0])).collect::<Vec<_>>()).unwrap());
    assert_eq!(z.stored(), d.stored());
    for k in 1..=19 {
        let x: Vec<Z> = numbers(2 * cols * k, k as u64).chunks(2).map(|p| [p[0], p[1]]).collect();
        let re: Vec<f64> = x.iter().map(|v| v[0]).collect();
        let (mut y, mut yr) = (vec![[f64::NAN; 2]; rows * k], vec![f64::NAN; rows * k]);
        z.mul(k, &x, &mut y);
        d.mul(k, &re, &mut yr);
        for i in 0..rows { for l in 0..k {
            let want = z.row(i).fold([0.0, 0.0], |s, (j, v)| { let x = x[j * k + l]; [s[0] + v[0] * x[0] - v[1] * x[1], s[1] + v[0] * x[1] + v[1] * x[0]] });
            assert!((0..2).all(|p| (y[i * k + l][p] - want[p]).abs() < 1e-13), "complex row {i} vector {l} of {k}");
            assert_eq!(yr[i * k + l], d.row(i).map(|(j, v)| v * re[j * k + l]).fold(0.0, |s, v| s + v), "row {i} vector {l} of {k}");
        } }
    }
}

#[test]
fn malformed_matrices_are_rejected() {
    let new = |start: &[usize], col: &[u32], val: &[f64]| Csr::new(2, 3, start.to_vec(), col.to_vec(), val.to_vec());
    assert!(new(&[0, 2, 3], &[0, 2, 1], &[1.0; 3]).is_ok());
    let bad: [(&[usize], &[u32], usize); 7] = [(&[0, 2], &[0, 2], 2), (&[1, 2, 3], &[0, 1, 2], 3), (&[0, 3, 2], &[0, 1], 2),
        (&[0, 1, 9], &[0, 1], 2), (&[0, 1, 2], &[0, 1], 1), (&[0, 2, 2], &[1, 1], 2), (&[0, 1, 2], &[0, 3], 2)];
    for (start, col, n) in bad { assert!(new(start, col, &vec![1.0; n]).is_err(), "{start:?} {col:?}") }
    assert!(Csr::from_entries(2, 2, &[(0, 2, 1.0)]).is_err());
    assert_eq!(Csr::from_entries(1, 1, &[(0, 0, 1.0), (0, 0, 2.0)]).unwrap().row(0).collect::<Vec<_>>(), [(0, 3.0)]);
}

#[test]
fn every_right_hand_side_is_solved_at_any_scale() {
    let (m, n) = (40, 1600);
    for wind in [0.0, 0.4] {
        let a = grid(m, wind);
        assert_eq!(a.is_symmetric(), wind == 0.0);
        for nrhs in [1, 3, 11] {
            let mut b = numbers(n * nrhs, 5);
            let scales = [1.0, 0.0, 1e300, 1e-290, 1e-3];
            for (l, b) in b.chunks_mut(n).enumerate() { for v in b { *v *= scales[l % 5] } }
            let (x, report, method) = a.solve(nrhs, &b, &SET);
            assert!(report.converged && report.steps < 200, "{report:?}");
            assert_eq!(method, if wind == 0.0 { Method::ConjugateGradients } else { Method::BiCgStab });
            for (l, (b, x)) in b.chunks(n).zip(x.chunks(n)).enumerate() {
                let s = scales[l % 5];
                let unit = |v: &[f64]| v.iter().map(|v| v / s).collect::<Vec<_>>();
                assert!(if s == 0.0 { x.iter().all(|&v| v == 0.0) } else { check(&a, &unit(b), &unit(x)) <= 1.01e-10 }, "vector {l}");
            }
        }
    }
}

#[test]
fn hard_systems_fall_back_and_failures_are_reported() {
    // Symmetric but indefinite, then a cyclic shift, on which both iterations break down at once.
    let flip = Csr::from_entries(2, 2, &[(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 1.0)]).unwrap();
    let shift = Csr::from_entries(50, 50, &(0..50).map(|i| (i, (i + 1) % 50, 1.0)).collect::<Vec<_>>()).unwrap();
    for (a, n) in [(flip, 2), (shift, 50)] {
        let b = numbers(n, 3);
        let (x, report, method) = a.solve(1, &b, &SET);
        assert!(report.converged && check(&a, &b, &x) < 1e-10, "{method:?} {report:?}");
    }
    let singular = Csr::from_entries(2, 2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)]).unwrap();
    assert!(!singular.solve(1, &[1.0, 2.0], &SET).1.converged);
    let (a, mut b) = (grid(9, 0.0), numbers(162, 1));
    b[100] = f64::NAN;
    let report = a.solve(2, &b, &SET).1;
    assert!(!report.converged && report.residuals[0] <= 1e-10 && report.residuals[1].is_nan());
    assert!(!a.solve(1, &b[..81], &Settings { max_steps: 0, ..SET }).1.residuals.is_empty());
    assert_eq!(residuals(81, 1, &|r, k, x, y| a.mul_rows(r, k, x, y), &b[..81], &[0.0; 81]), [1.0]);
}

/// Single-precision steps must not slow down systems that are too ill-conditioned for them.
#[test]
fn ill_conditioned_systems_leave_single_precision_in_time() {
    let (m, n, mut e) = (200, 40_000, vec![]);
    for i in 0..n { for j in [i + 1, i + m].into_iter().filter(|&j| j < n && (j == i + m || j % m > 0)) {
        e.extend([(i, j, -1.0), (j, i, -1.0), (i, i, 1.0), (j, j, 1.0)]);
    } }
    e.extend((0..n).map(|i| (i, i, 1e-5)));
    let (a, b) = (Csr::from_entries(n, n, &e).unwrap(), numbers(n, 4));
    let inverse: Vec<f64> = (0..n).map(|i| 1.0 / a.row(i).find(|e| e.0 == i).unwrap().1).collect();
    let (_, double) = cg(n, 1, &|r, k, x, y| a.mul_rows(r, k, x, y), Precond::Diagonal(&inverse), &b, &SET);
    let (x, mixed, _) = a.solve(1, &b, &SET);
    assert!(double.converged && mixed.converged && check(&a, &b, &x) <= 1.01e-10);
    assert!(mixed.steps <= double.steps + 500, "{} steps, {} in f64 alone", mixed.steps, double.steps);
}

/// The rearranged matrix adds the same numbers in the same order: neighbouring, near and far columns, equal and
/// different values, rows of any length and a last task that is not full.
#[test]
fn prepared_products_have_the_same_bits() {
    let (rows, cols) = (4096 * 2 + 1003, 200_000);
    let mut random = Rng(77);
    let mut pick = |n: usize| ((random.sym() * 0.5 + 0.5) * n as f64) as usize % n;
    let mut entries = Vec::new();
    for i in 0..rows {
        for d in 0..3 { entries.push((i, i + d * 50, if i / 512 % 2 == 0 { 1.5 } else { 0.1 + pick(1000) as f64 })) }
        for _ in 0..pick(4) { entries.push((i, 300 + pick(60_000), 1.0 / (1 + pick(99)) as f64)) }
        if i % 7 < 5 { entries.push((i, 70_000 + pick(130_000), -0.3)) }
    }
    entries.retain(|e| e.0 % 1001 != 5); // some empty rows
    let a = Csr::from_entries(rows, cols, &entries).unwrap();
    let x: Vec<f64> = (0..cols * 2).map(|_| random.sym()).collect();
    let fast = a.prepare();
    let bits = |y: &[f64]| y.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    for k in 1..3 {
        let (mut plain, mut quick) = (vec![0.0; rows * k], vec![1.0; rows * k]);
        a.mul(k, &x[..cols * k], &mut plain);
        fast.mul(k, &x[..cols * k], &mut quick);
        assert_eq!(bits(&plain), bits(&quick));
        for part in [0..4096, 4096..rows, 8192..rows, 17..5000, 4096..4100, 40..40] {
            let mut y = vec![2.0; part.len() * k];
            fast.mul_rows(part.clone(), k, &x[..cols * k], &mut y);
            assert_eq!(bits(&y), bits(&plain[part.start * k..part.end * k]));
        }
    }
}

/// Columns beyond 2^31 do not fit the signed positions of the AVX2 gather; the prepared product used to crash there.
#[test]
#[ignore = "reserves 17 GB of address space, but touches only a few pages"]
fn prepared_products_reach_columns_beyond_2_31() {
    let cols = (1usize << 31) + 64;
    let mut x = vec![0.0; cols];
    for i in 0..8 { (x[i], x[(1 << 31) + i]) = (1.0 + i as f64, 10.0 * i as f64) }
    let entries: Vec<_> = (0..8).flat_map(|i| [(i, i, 1.0), (i, if i % 2 == 0 { (1 << 31) + i } else { 100_000 + i }, 2.0)]).collect();
    let a = Csr::from_entries(8, cols, &entries).unwrap();
    let mut y = vec![0.0; 8];
    a.prepare().mul(1, &x, &mut y);
    assert_eq!(y, [1.0, 2.0, 43.0, 4.0, 85.0, 6.0, 127.0, 8.0]);
}
