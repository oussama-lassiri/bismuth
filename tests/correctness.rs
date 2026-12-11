//! Correctness gate: `bismuth::gemm_{f64,f32}` against the system OpenBLAS
//! (`cblas_dgemm` / `cblas_sgemm`). FROZEN: see AGENTS.md; scripts/gate.sh
//! refuses any change to this file.
//!
//! Run: `OPENBLAS_NUM_THREADS=1 cargo test --release` (add `-- --nocapture`
//! to see the worst error/tolerance ratio per test).
//!
//! Every case checks, on the logical elements of C:
//! 1. no NaN (inputs are finite; with beta == 0, C starts as all-NaN, so any
//!    read of C before overwriting it shows up here);
//! 2. `max_abs_err <= eps * sqrt(k) * (|A|max * |B|max * |alpha| + |C0|max * |beta|)`
//!    with eps = 1e-12 (f64) / 1e-4 (f32). `|X|max` is the largest absolute
//!    entry (the entrywise infinity norm), which matches the sqrt(k)
//!    random-walk error model.
//!
//! and, on the rest of each buffer:
//! 3. padding of C (ldc > rows) is bit-for-bit unchanged;
//! 4. padding of A and B is NaN, so reading it into a result is caught by (1).
//!
//! Buffers have the minimal BLAS length `ld * (major - 1) + minor`, so any
//! over-read past the last element panics in safe code.
//!
//! Coverage:
//! - `dims_*`: every edge dimension in every position (m, n, k), each under all
//!   4 transposes x 2 layouts, rotating alpha/beta and leading-dim padding;
//! - `scalars_*`: every alpha x beta pair (16) x 4 transposes x 2 layouts;
//! - `big_*`: block-crossing shapes up to 513^3, all transposes and layouts.

#[path = "../src/ffi_openblas.rs"]
mod ffi_openblas;

use bismuth::{gemm_f32, gemm_f64, Layout, Transpose};
use std::fmt::Debug;
use std::sync::Once;

const DIMS: [usize; 22] = [
    1, 2, 3, 4, 7, 8, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 257, 513,
];
const SCALARS: [f64; 4] = [0.0, 1.0, -1.0, 2.37];
const TRANS: [(Transpose, Transpose); 4] = [
    (Transpose::NoTrans, Transpose::NoTrans),
    (Transpose::NoTrans, Transpose::Trans),
    (Transpose::Trans, Transpose::NoTrans),
    (Transpose::Trans, Transpose::Trans),
];
const LAYOUTS: [Layout; 2] = [Layout::ColMajor, Layout::RowMajor];
/// Extra leading-dimension padding for (A, B, C). Distinct per matrix so a
/// swapped lda/ldb/ldc cannot pass by coincidence.
const PADS: [(usize, usize, usize); 4] = [(0, 0, 0), (7, 3, 5), (5, 0, 11), (0, 9, 1)];
/// Fill value for C's padding; must survive untouched.
const C_SENTINEL: f64 = -7777.25;

trait Elem: Copy + PartialEq + Debug {
    const EPS: f64;
    const NAME: &'static str;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    #[allow(clippy::too_many_arguments)]
    fn bismuth(
        layout: Layout, ta: Transpose, tb: Transpose, m: usize, n: usize, k: usize,
        alpha: Self, a: &[Self], lda: usize, b: &[Self], ldb: usize,
        beta: Self, c: &mut [Self], ldc: usize,
    );
    #[allow(clippy::too_many_arguments)]
    fn openblas(
        row_major: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize,
        alpha: Self, a: &[Self], lda: usize, b: &[Self], ldb: usize,
        beta: Self, c: &mut [Self], ldc: usize,
    );
}

impl Elem for f64 {
    const EPS: f64 = 1e-12;
    const NAME: &'static str = "f64";
    fn from_f64(x: f64) -> Self { x }
    fn to_f64(self) -> f64 { self }
    fn bismuth(
        layout: Layout, ta: Transpose, tb: Transpose, m: usize, n: usize, k: usize,
        alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize,
        beta: f64, c: &mut [f64], ldc: usize,
    ) {
        gemm_f64(layout, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
    fn openblas(
        row_major: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize,
        alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize,
        beta: f64, c: &mut [f64], ldc: usize,
    ) {
        ffi_openblas::dgemm(row_major, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
}

impl Elem for f32 {
    const EPS: f64 = 1e-4;
    const NAME: &'static str = "f32";
    fn from_f64(x: f64) -> Self { x as f32 }
    fn to_f64(self) -> f64 { self as f64 }
    fn bismuth(
        layout: Layout, ta: Transpose, tb: Transpose, m: usize, n: usize, k: usize,
        alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize,
        beta: f32, c: &mut [f32], ldc: usize,
    ) {
        gemm_f32(layout, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
    fn openblas(
        row_major: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize,
        alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize,
        beta: f32, c: &mut [f32], ldc: usize,
    ) {
        ffi_openblas::sgemm(row_major, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
}

/// Pins OpenBLAS to one thread regardless of the environment: the test
/// harness already runs cases in parallel.
fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| ffi_openblas::set_num_threads(1));
}

/// splitmix64: deterministic, so a failing case reproduces exactly.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    layout: Layout,
    ta: Transpose,
    tb: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    beta: f64,
    pad: (usize, usize, usize),
}

/// A stored matrix: `major` lines of `minor` contiguous elements, stride `ld`.
struct Stored {
    minor: usize,
    major: usize,
    ld: usize,
}

impl Stored {
    fn new(layout: Layout, rows: usize, cols: usize, pad: usize) -> Self {
        let (minor, major) = match layout {
            Layout::ColMajor => (rows, cols),
            Layout::RowMajor => (cols, rows),
        };
        Stored { minor, major, ld: minor + pad }
    }
    fn len(&self) -> usize {
        self.ld * (self.major - 1) + self.minor
    }
    fn is_logical(&self, idx: usize) -> bool {
        idx % self.ld < self.minor
    }
    /// Buffer with random logical entries and `pad_value` everywhere else.
    fn fill<T: Elem>(&self, rng: &mut Rng, pad_value: f64) -> Vec<T> {
        (0..self.len())
            .map(|i| T::from_f64(if self.is_logical(i) { rng.unit() } else { pad_value }))
            .collect()
    }
    fn max_abs<T: Elem>(&self, buf: &[T]) -> f64 {
        (0..buf.len())
            .filter(|&i| self.is_logical(i))
            .fold(0.0, |acc, i| acc.max(buf[i].to_f64().abs()))
    }
}

/// Runs one case; returns `Ok(err / tol)` or `Err(description)`.
fn run_case<T: Elem>(case: &Case, seed: u64) -> Result<f64, String> {
    let Case { layout, ta, tb, m, n, k, alpha, beta, pad } = *case;
    let trans_a = ta == Transpose::Trans;
    let trans_b = tb == Transpose::Trans;
    let (ar, ac) = if trans_a { (k, m) } else { (m, k) };
    let (br, bc) = if trans_b { (n, k) } else { (k, n) };
    let sa = Stored::new(layout, ar, ac, pad.0);
    let sb = Stored::new(layout, br, bc, pad.1);
    let sc = Stored::new(layout, m, n, pad.2);

    let mut rng = Rng(seed);
    let a: Vec<T> = sa.fill(&mut rng, f64::NAN);
    let b: Vec<T> = sb.fill(&mut rng, f64::NAN);
    let c0: Vec<T> = sc.fill(&mut rng, C_SENTINEL);
    let (alpha_t, beta_t) = (T::from_f64(alpha), T::from_f64(beta));

    // Expected: OpenBLAS on the real C (or zeros when beta == 0, since C is
    // not an input then).
    let mut expected = c0.clone();
    if beta == 0.0 {
        for (i, x) in expected.iter_mut().enumerate() {
            if sc.is_logical(i) {
                *x = T::from_f64(0.0);
            }
        }
    }
    T::openblas(layout == Layout::RowMajor, trans_a, trans_b, m, n, k,
        alpha_t, &a, sa.ld, &b, sb.ld, beta_t, &mut expected, sc.ld);

    // Actual: bismuth, with C poisoned to NaN when beta == 0.
    let mut actual = c0.clone();
    if beta == 0.0 {
        for (i, x) in actual.iter_mut().enumerate() {
            if sc.is_logical(i) {
                *x = T::from_f64(f64::NAN);
            }
        }
    }
    T::bismuth(layout, ta, tb, m, n, k, alpha_t, &a, sa.ld, &b, sb.ld, beta_t, &mut actual, sc.ld);

    let c_norm = if beta == 0.0 { 0.0 } else { sc.max_abs(&c0) };
    let tol = T::EPS
        * (k as f64).sqrt()
        * (sa.max_abs(&a) * sb.max_abs(&b) * alpha_t.to_f64().abs() + c_norm * beta_t.to_f64().abs());

    let mut max_err = 0.0f64;
    for i in 0..actual.len() {
        let (got, want) = (actual[i].to_f64(), expected[i].to_f64());
        if !sc.is_logical(i) {
            if got.to_bits() != want.to_bits() || got != C_SENTINEL {
                return Err(format!("C padding modified at index {i}: {got} (expected {C_SENTINEL})"));
            }
            continue;
        }
        if want.is_nan() {
            return Err(format!("OpenBLAS produced NaN at index {i}; harness bug"));
        }
        if got.is_nan() {
            return Err(format!("NaN in C at index {i} (beta == 0 must not read C)"));
        }
        max_err = max_err.max((got - want).abs());
    }
    if max_err <= tol {
        Ok(if tol > 0.0 { max_err / tol } else { 0.0 })
    } else {
        Err(format!("max_abs_err {max_err:e} > tol {tol:e}"))
    }
}

/// Runs all cases, then fails once with up to 10 described failures.
fn run_all<T: Elem>(name: &str, cases: &[Case]) {
    init();
    let mut failures = Vec::new();
    let mut worst = 0.0f64;
    for (i, case) in cases.iter().enumerate() {
        let seed = 0xB15_0000 ^ ((i as u64) << 20) ^ (case.m * 1_000_003 + case.n * 1009 + case.k) as u64;
        match run_case::<T>(case, seed) {
            Ok(ratio) => worst = worst.max(ratio),
            Err(why) => failures.push(format!("{case:?}: {why}")),
        }
    }
    eprintln!("{name}<{}>: {} cases, worst err/tol = {worst:.3e}", T::NAME, cases.len());
    if !failures.is_empty() {
        let shown: Vec<_> = failures.iter().take(10).cloned().collect();
        panic!("{} of {} cases failed:\n{}", failures.len(), cases.len(), shown.join("\n"));
    }
}

/// All 8 (transpose pair, layout) combinations.
fn trans_layouts() -> impl Iterator<Item = (Transpose, Transpose, Layout)> {
    TRANS.iter().flat_map(|&(ta, tb)| LAYOUTS.iter().map(move |&l| (ta, tb, l)))
}

/// Every dimension in every position, under every transpose/layout, with
/// alpha/beta and padding rotating so each appears throughout.
fn dims_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut rot = 0usize;
    for (i, &d) in DIMS.iter().enumerate() {
        let c1 = DIMS[(i + 7) % DIMS.len()];
        let c2 = DIMS[(i + 15) % DIMS.len()];
        for (m, n, k) in [(d, c1, c2), (c1, d, c2), (c1, c2, d)] {
            for (ta, tb, layout) in trans_layouts() {
                let alpha = SCALARS[rot % 4];
                let beta = SCALARS[(rot / 4) % 4];
                let pad = PADS[rot % PADS.len()];
                // Offsets keep alpha, beta and pad from locking together.
                rot += 5;
                cases.push(Case { layout, ta, tb, m, n, k, alpha, beta, pad });
            }
        }
    }
    cases
}

/// Every (alpha, beta) pair under every transpose/layout, on one padded and
/// one tight odd shape.
fn scalars_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for ((m, n, k), pad) in [((33, 17, 65), (7, 3, 5)), ((4, 129, 7), (0, 0, 0))] {
        for &alpha in &SCALARS {
            for &beta in &SCALARS {
                for (ta, tb, layout) in trans_layouts() {
                    cases.push(Case { layout, ta, tb, m, n, k, alpha, beta, pad });
                }
            }
        }
    }
    cases
}

/// Shapes that cross typical MC/KC/NC block edges, all transposes/layouts.
fn big_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let shapes = [(513, 257, 255), (255, 513, 257), (257, 255, 513), (513, 513, 513)];
    for (s, &(m, n, k)) in shapes.iter().enumerate() {
        for (j, (ta, tb, layout)) in trans_layouts().enumerate() {
            let (alpha, beta) = if (s + j) % 2 == 0 { (2.37, -1.0) } else { (1.0, 0.0) };
            let pad = PADS[(s + j) % PADS.len()];
            cases.push(Case { layout, ta, tb, m, n, k, alpha, beta, pad });
        }
    }
    cases
}

#[test]
fn dims_f64() {
    run_all::<f64>("dims", &dims_cases());
}

#[test]
fn dims_f32() {
    run_all::<f32>("dims", &dims_cases());
}

#[test]
fn scalars_f64() {
    run_all::<f64>("scalars", &scalars_cases());
}

#[test]
fn scalars_f32() {
    run_all::<f32>("scalars", &scalars_cases());
}

#[test]
fn big_f64() {
    run_all::<f64>("big", &big_cases());
}

#[test]
fn big_f32() {
    run_all::<f32>("big", &big_cases());
}

/// The suite itself must have teeth: a wrong result has to fail.
#[test]
fn harness_rejects_wrong_results() {
    init();
    let (m, n, k) = (17, 13, 9);
    let mut rng = Rng(42);
    let a: Vec<f64> = (0..m * k).map(|_| rng.unit()).collect();
    let b: Vec<f64> = (0..k * n).map(|_| rng.unit()).collect();
    let mut want = vec![0.0; m * n];
    ffi_openblas::dgemm(false, false, false, m, n, k, 1.0, &a, m, &b, k, 0.0, &mut want, m);
    let mut got = vec![f64::NAN; m * n];
    gemm_f64(Layout::ColMajor, Transpose::NoTrans, Transpose::NoTrans, m, n, k, 1.0, &a, m, &b, k, 0.0, &mut got, m);
    let tol = f64::EPS * (k as f64).sqrt();
    let err = got.iter().zip(&want).fold(0.0f64, |e, (x, y)| e.max((x - y).abs()));
    assert!(err <= tol, "baseline disagrees with OpenBLAS: {err:e}");
    // Perturb one entry by far less than a real bug would: must exceed tol.
    got[5] += 1e-9;
    let err = got.iter().zip(&want).fold(0.0f64, |e, (x, y)| e.max((x - y).abs()));
    assert!(err > tol, "tolerance too loose to catch a 1e-9 error");
}
