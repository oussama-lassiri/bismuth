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

/// `-div(c grad u) + shift u` on a box; `c(i, d)` belongs to the face between cell `i` and its neighbour in direction `d`.
fn flow(size: [usize; 3], shift: f64, c: impl Fn(usize, usize) -> f64) -> Csr<f64> {
    let (n, step) = (size.iter().product(), [1, size[0], size[0] * size[1]]);
    let mut e: Vec<_> = (0..n).map(|i| (i, i, shift)).collect();
    for i in 0..n { for d in 0..3 { if i / step[d] % size[d] + 1 < size[d] {
        let (j, c) = (i + step[d], c(i, d));
        e.extend([(i, j, -c), (j, i, -c), (i, i, c), (j, j, c)]);
    } } }
    Csr::from_entries(n, n, &e).unwrap()
}

/// Systems on which plain iterations need hundreds or thousands of steps. The limits leave room for about half as many
/// steps again as were measured.
#[test]
fn slow_systems_are_solved_in_few_steps() {
    let smooth = flow([200, 200, 1], 1e-4, |_, _| 1.0);
    let jumps = flow([30, 30, 30], 1e-2, |i, _| if (i % 30 / 10 + i / 30 % 30 / 10 + i / 9000) % 2 == 0 { 1.0 } else { 1e4 });
    // Random cubes of 4^3 cells, each conducting well or badly. Their coarse matrices have large positive entries.
    let mut random = Rng(3);
    let cube: Vec<f64> = (0..1000).map(|_| if random.sym() > 0.0 { 1.0 } else { 1e3 }).collect();
    let conducts = |i: usize| cube[i % 40 / 4 + 10 * (i / 40 % 40 / 4) + 100 * (i / 1600 / 4)];
    let cubes = flow([40, 40, 40], 1e-2, |i, d| {
        let (a, b) = (conducts(i), conducts(i + [1, 40, 1600][d]));
        2.0 * a * b / (a + b)
    });
    // Soft sheets between stiff ones: all couplings of a soft row are weak compared with those of its neighbours.
    let sheets = flow([60, 60, 20], 1e-3, |i, d| match (d, i % 60 % 5 == 0) { (0, _) => 120.0, (_, true) => 20.0, (1, _) => 750.0, _ => 15_000.0 });
    // A grid whose first cell is also coupled to all others and to 800 unknowns of its own. Those cannot be grouped.
    let hub = {
        let (cells, n) = (10_000, 10_800);
        let grid = flow([100, 100, 1], 1e-5, |_, _| 1.0);
        let mut e: Vec<_> = (0..cells).flat_map(|i| grid.row(i).map(move |(j, v)| (i, j, v))).collect();
        for i in 1..n { e.extend([(0, i, -1e-3), (i, 0, -1e-3), (i, i, 1e-3), (0, 0, 1e-3)]) }
        Csr::from_entries(n, n, &e).unwrap()
    };
    // Bodies in one or two common surroundings, which are unknowns too: coupled to every cell, weakly or strongly.
    let surrounded = |first: bool, count: usize, leak: f64| {
        let (cells, n) = (40_000, 40_000 + count);
        let (body, hubs) = if first { (count, 0) } else { (0, cells) };
        let grid = flow([200, 200, 1], 0.0, |_, _| 1.0);
        let mut e: Vec<_> = (0..cells).flat_map(|i| grid.row(i).map(move |(j, v)| (body + i, body + j, v))).collect();
        for h in hubs..hubs + count { e.push((h, h, 1.0)); for i in body..body + cells { e.extend([(h, i, -leak), (i, h, -leak), (i, i, leak), (h, h, leak)]) } }
        Csr::from_entries(n, n, &e).unwrap()
    };
    let (weakly, strongly, twice) = (surrounded(false, 1, 1e-4), surrounded(true, 1, 0.1), surrounded(false, 2, 1e-5));
    let flat = flow([200, 200, 1], 1e-5, |_, d| if d == 0 { 1.0 } else { 1e-3 });
    // So close to singular that f32 loses the constant part of the solution.
    let nearly_singular = flow([200, 200, 1], 1e-7, |_, _| 1.0);
    let chain = flow([40_000, 1, 1], 1e-4, |_, _| 1.0);
    let turned = |a: &Csr<f64>| {
        let n = a.shape().0;
        Csr::from_entries(n, n, &(0..n).flat_map(|i| a.row(i).map(move |(j, v)| (i, j, -v))).collect::<Vec<_>>()).unwrap()
    };
    // A flow that turns around the centre, stronger than the diffusion, with the coupling taken from upstream.
    let swirl = |speed: f64| {
        let m = 200usize;
        let mut e = Vec::new();
        for i in 0..m * m {
            let along = |at: usize| (at as f64 / m as f64 - 0.5) * 2.0 * speed;
            let (u, v) = (-along(i / m), along(i % m));
            let sides = [(i % m > 0, i.wrapping_sub(1), u), (i % m + 1 < m, i + 1, -u), (i >= m, i.wrapping_sub(m), v), (i + m < m * m, i + m, -v)];
            for (inside, j, flow) in sides { e.push((i, i, 1.0 + f64::max(flow, 0.0))); if inside { e.push((i, j, -1.0 - f64::max(flow, 0.0))) } }
        }
        Csr::from_entries(m * m, m * m, &e).unwrap()
    };
    let box27 = {
        let m = 24usize;
        let at = |i: usize| [i % m, i / m % m, i / m / m];
        let near = |i: usize| (0..27).filter_map(move |d| {
            let to: [usize; 3] = core::array::from_fn(|p| (at(i)[p] + [d % 3, d / 3 % 3, d / 9][p]).wrapping_sub(1));
            to.iter().all(|&t| t < m).then(|| to[0] + m * (to[1] + m * to[2]))
        });
        let e: Vec<_> = (0..m * m * m).flat_map(|i| near(i).map(move |j| (i, j, if i == j { 26.0 } else { -1.0 }))).collect();
        Csr::from_entries(m * m * m, m * m * m, &e).unwrap()
    };
    use Method::{BiCgStab, ConjugateGradients};
    let cases = [("smooth", &smooth, ConjugateGradients, 80), ("turned", &turned(&smooth), ConjugateGradients, 80), ("jumps", &jumps, ConjugateGradients, 90),
        ("cubes", &cubes, ConjugateGradients, 80), ("flat", &flat, ConjugateGradients, 90), ("sheets", &sheets, ConjugateGradients, 270), ("hub", &hub, ConjugateGradients, 90), ("weakly surrounded", &weakly, ConjugateGradients, 90), ("strongly surrounded", &strongly, ConjugateGradients, 90),
        ("two surroundings", &twice, ConjugateGradients, 90), ("nearly singular", &nearly_singular, ConjugateGradients, 100), ("chain", &chain, ConjugateGradients, 100),
        ("box", &box27, ConjugateGradients, 80), ("wind", &grid(200, 0.02), BiCgStab, 110), ("strong wind", &grid(200, 0.4), BiCgStab, 120),
        ("swirl", &swirl(3.0), BiCgStab, 130), ("strong swirl", &swirl(300.0), BiCgStab, 250)];
    for (name, a, want, most) in cases {
        let n = a.shape().0;
        for nrhs in [1, 3] {
            let b = numbers(n * nrhs, 9);
            let (x, report, method) = a.solve(nrhs, &b, &SET);
            println!("{name}: {} steps for {nrhs}, {:?}", report.steps, report.residuals);
            assert!(report.converged && method == want && report.steps <= most, "{name} with {nrhs}: {method:?} {report:?}");
            for (b, x) in b.chunks(n).zip(x.chunks(n)) { assert!(check(a, b, x) <= 1.01e-10, "{name}") }
        }
    }
}

/// Next to an unknown without a row or a part without a fixed point, multigrid must tell rounding from small numbers. Both
/// kinds are here: free parts of three unknowns, which shrink to nothing but rounding, and grids that only a tiny shift
/// keeps regular. Their right-hand sides need that shift. Neither may depend on the unit of the matrix.
#[test]
fn rounding_is_told_from_small_numbers_at_any_scale() {
    let (m, mut random) = (20 * 900, Rng(8));
    let block = |at: usize, a: &Csr<f64>| (0..a.shape().0).flat_map(|i| a.row(i).map(move |(j, v)| (at + i, at + j, v)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let nearly: Vec<_> = (0..20).flat_map(|p| block(p * 900, &flow([30, 30, 1], 1e-10 * 1.7f64.powi(p as i32 % 12), |_, _| 1.0))).collect();
    let mut small = block(0, &flow([150, 120, 1], 0.0, |_, _| 1.0));
    for i in (0..1500).map(|p| m + 3 * p) { for i in [i, i + 1] {
        let c = 1.5 + random.sym();
        small.extend([(i, i, c), (i + 1, i + 1, c), (i, i + 1, -c), (i + 1, i, -c)]);
    } }
    let mut both = nearly.clone();
    both.extend(block(m, &flow([100, 100, 1], 0.0, |_, _| 1.0)));
    for (name, n, entries, needs) in [("shifts and empty row", m + 1, nearly, m), ("shifts and free grid", m + 10_000, both, m), ("small free parts", m + 4500, small, 0)] {
        let mut steps = Vec::new();
        for scale in [1.0, 1e150, 1e-150] {
            let a = Csr::from_entries(n, n, &entries.iter().map(|e| (e.0, e.1, e.2 * scale)).collect::<Vec<_>>()).unwrap();
            let x = numbers(n, 4);
            // The first `needs` equations have a solution for every right-hand side, the others for this one.
            let b: Vec<f64> = (0..n).map(|i| if i < needs { x[i] * scale } else { a.row(i).map(|(j, v)| v * x[j]).sum() }).collect();
            let (x, report, _) = a.solve(1, &b, &Settings { tol: 1e-6, ..SET });
            let unit = |b: &[f64]| b.iter().map(|b| b / scale).collect::<Vec<_>>();
            let one = Csr::from_entries(n, n, &entries).unwrap();
            println!("{name} times {scale:e}: {} steps, {:?}", report.steps, report.residuals);
            assert!(report.converged && check(&one, &unit(&b), &x) <= 1.01e-6, "{name} times {scale:e}: {report:?}");
            steps.push(report.steps);
        }
        assert!(steps.iter().all(|&s| s <= 130), "{name}: {steps:?}");
    }
}

/// Coarse matrices of graphs without any geometry fill in. The solver must notice and do without them.
#[test]
fn graphs_that_fill_in_are_still_solved() {
    let n = 20_000;
    let mut random = Rng(5);
    let mut pick = |n: usize| ((random.sym() * 0.5 + 0.5) * n as f64) as usize % n;
    let mut e = vec![(0, 0, 1.0)];
    let mut join = |i: usize, j: usize, w: f64| if i != j { e.extend([(i, j, -w), (j, i, -w), (i, i, w), (j, j, w)]) };
    for i in 1..n { join(i - 1, i, 1.0); if pick(20) == 0 { join(i, pick(n), 1.0) } } // a long ring with shortcuts
    for i in 0..n { join(n - 1, i, 1e-3) } // and one unknown coupled to all others
    let (a, b) = (Csr::from_entries(n, n, &e).unwrap(), numbers(n, 6));
    let (x, report, method) = a.solve(1, &b, &SET);
    assert!(report.converged && method == Method::ConjugateGradients && check(&a, &b, &x) <= 1.01e-10, "{method:?} {report:?}");
    // A random graph is easy but for one component, which f32 cannot resolve.
    let mut e = vec![(0, 0, 0.01)];
    let mut random = Rng(5);
    for i in 0..n { for _ in 0..5 {
        let j = ((random.sym() * 0.5 + 0.5) * n as f64) as usize % n;
        if i != j { e.extend([(i, j, -1.0), (j, i, -1.0), (i, i, 1.0), (j, j, 1.0)]) }
    } }
    let a = Csr::from_entries(n, n, &e).unwrap();
    let (x, report, _) = a.solve(1, &b, &SET);
    assert!(report.converged && report.steps < 130 && check(&a, &b, &x) <= 1.01e-10, "{report:?}");
}

/// Hermitian, damped wave and arbitrary complex systems, against a plain loop.
#[test]
fn complex_systems_are_solved_in_one_call() {
    let (m, n) = (90usize, 8100);
    let build = |entry: &dyn Fn(usize, usize) -> Z| {
        let mut e = Vec::new();
        for i in 0..n { for (there, j) in [(true, i), (i % m > 0, i.wrapping_sub(1)), (i % m + 1 < m, i + 1), (i >= m, i.wrapping_sub(m)), (i + m < n, i + m)] {
            if there { e.push((i, j, entry(i, j))) }
        } }
        Csr::from_complex_entries(n, n, &e).unwrap()
    };
    // Hopping in a magnetic field: the phase belongs to the link and changes sign with its direction.
    let field = |i: usize, j: usize| if i == j { [4.05, 0.0] } else {
        let angle = if i.abs_diff(j) == 1 { 0.0 } else { 0.3 * (i % m) as f64 };
        [-angle.cos(), if j > i { -angle.sin() } else { angle.sin() }]
    };
    let hermitian = build(&field);
    let damped = build(&|i, j| if i == j { [3.6, 0.5] } else { [-1.0, 0.0] });
    let turned = build(&|i, j| { let v = field(i, j); if i == j { [0.0, -4.5] } else { [v[1], -v[0]] } }); // -i times it
    let slow_wave = build(&|i, j| if i == j { [3.0, 0.1] } else { [-1.0, 0.0] });
    let slow_diffusion = build(&|i, j| if i == j { [2.4 - 8e-5, 3.2 + 6e-5] } else { [-0.6, -0.8] }); // times 0.6 + 0.8 i
    assert!(hermitian.is_hermitian() && !turned.is_hermitian() && !damped.is_hermitian());
    use Method::{BiCgStab, ConjugateGradients};
    let cases = [("hermitian", &hermitian, ConjugateGradients, 90), ("turned", &turned, ConjugateGradients, 90), ("damped", &damped, BiCgStab, 120),
        ("slow wave", &slow_wave, BiCgStab, 900), ("slow diffusion", &slow_diffusion, BiCgStab, 90)];
    for (name, a, want, most) in cases {
        for nrhs in [1, 3] {
            let b: Vec<Z> = numbers(2 * n * nrhs, 12).chunks(2).map(|v| [v[0], v[1]]).collect();
            let (x, report, method) = a.solve(nrhs, &b, &SET);
            println!("{name}: {} steps for {nrhs}, {:?}", report.steps, report.residuals);
            assert!(report.converged && method == want && report.steps <= most, "{name}: {method:?} {report:?}");
            for (l, (b, x)) in b.chunks(n).zip(x.chunks(n)).enumerate() {
                let (mut r2, mut b2) = (0.0, 0.0);
                for i in 0..n {
                    let ax = a.row(i).fold([0.0, 0.0], |s, (j, v)| [s[0] + v[0] * x[j][0] - v[1] * x[j][1], s[1] + v[0] * x[j][1] + v[1] * x[j][0]]);
                    r2 += (b[i][0] - ax[0]).powi(2) + (b[i][1] - ax[1]).powi(2);
                    b2 += b[i][0].powi(2) + b[i][1].powi(2);
                }
                let r = f64::sqrt(r2 / b2);
                assert!(r <= 1.01e-10 && (r - report.residuals[l]).abs() < 1e-14, "{name}: {r:e}");
            }
        }
    }
    let empty = Csr::from_complex_entries(0, 0, &[]).unwrap();
    assert!(empty.solve(2, &[], &SET).1.converged);
}

#[test]
fn more_rows_than_any_memory_holds_are_an_error() {
    for rows in [usize::MAX, usize::MAX - 1, isize::MAX as usize / 8] { assert!(Csr::<f64>::from_entries(rows, 1, &[]).is_err()) }
}

/// A prepared matrix rejects the same rows as the plain one. Rows at whole tasks take a path of their own.
#[test]
#[should_panic(expected = "rows out of range")]
fn prepared_products_reject_rows_outside_the_matrix() {
    let a = grid(3, 0.0);
    a.prepare().mul_rows(0..1 << 16, 1, &[1.0; 9], &mut vec![0.0; 1 << 16]);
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
