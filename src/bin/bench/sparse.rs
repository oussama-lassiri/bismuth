//! Opt-in suite `sparse`: products and complete solves against Intel oneMKL's sparse routines on the same arrays.
//! MKL gets its own analysis step (hints and optimize), untimed. MKL has no such solver, so its product runs inside
//! Bismuth's f64 iteration; `Csr::solve` is timed with its setup. Every solve must reach a residual of 1e-10.
use bismuth::dl::Lib;
use bismuth::iterative::{bicgstab, cg, Precond, Settings};
use bismuth::sparse::Csr;
use core::ffi::c_void;
use std::time::Instant;
type Handle = *mut c_void;
/// `struct matrix_descr`: general matrix, the other two fields unused.
#[repr(C)] #[derive(Clone, Copy)] struct Kind(i32, i32, i32);
const GENERAL: Kind = Kind(20, 0, 0);
const PLAIN: i32 = 10; // SPARSE_OPERATION_NON_TRANSPOSE
const BY_ROW: i32 = 101; // SPARSE_LAYOUT_ROW_MAJOR
type Create = unsafe extern "C" fn(*mut Handle, i32, i32, i32, *const i32, *const i32, *const i32, *const f64) -> i32;
type HintMv = unsafe extern "C" fn(Handle, i32, Kind, i32) -> i32;
type HintMm = unsafe extern "C" fn(Handle, i32, Kind, i32, i32, i32) -> i32;
type Mv = unsafe extern "C" fn(i32, f64, Handle, Kind, *const f64, f64, *mut f64) -> i32;
type Mm = unsafe extern "C" fn(i32, f64, Handle, Kind, i32, *const f64, i32, i32, f64, *mut f64, i32) -> i32;

/// The arrays outlive the handle, which MKL keeps pointing into them.
struct Mkl { mv: Mv, mm: Mm, one: usize, eight: usize, n: usize, _start: Vec<i32>, _col: Vec<i32>, _val: Vec<f64> }
impl Mkl {
    fn new(start: &[usize], col: &[u32], val: &[f64]) -> Self {
        let (lib, n) = (Lib::mkl(), start.len() - 1);
        let (start, col, val): (Vec<i32>, Vec<i32>, _) = (start.iter().map(|&v| v as i32).collect(), col.iter().map(|&v| v as i32).collect(), val.to_vec());
        // SAFETY: LP64 oneMKL prototypes; the arrays are valid CSR with n rows and stay alive in `Self`.
        unsafe {
            let make = |eight: bool| {
                let mut h: Handle = core::ptr::null_mut();
                assert_eq!(lib.sym::<Create>("mkl_sparse_d_create_csr")(&mut h, 0, n as i32, n as i32, start.as_ptr(), start.as_ptr().add(1), col.as_ptr(), val.as_ptr()), 0);
                if eight { assert_eq!(lib.sym::<HintMm>("mkl_sparse_set_mm_hint")(h, PLAIN, GENERAL, BY_ROW, 8, 1000), 0) }
                else { assert_eq!(lib.sym::<HintMv>("mkl_sparse_set_mv_hint")(h, PLAIN, GENERAL, 1000), 0) }
                assert_eq!(lib.sym::<unsafe extern "C" fn(Handle) -> i32>("mkl_sparse_optimize")(h), 0);
                h as usize
            };
            Mkl { mv: lib.sym("mkl_sparse_d_mv"), mm: lib.sym("mkl_sparse_d_mm"), one: make(false), eight: make(true), n, _start: start, _col: col, _val: val }
        }
    }
    fn mul(&self, k: usize, x: &[f64], y: &mut [f64]) {
        assert!(x.len() >= self.n * k && y.len() >= self.n * k && (k == 1 || k == 8));
        // SAFETY: lengths checked above; the handles describe an n x n matrix.
        let status = unsafe {
            if k == 1 { (self.mv)(PLAIN, 1.0, self.one as Handle, GENERAL, x.as_ptr(), 0.0, y.as_mut_ptr()) }
            else { (self.mm)(PLAIN, 1.0, self.eight as Handle, GENERAL, BY_ROW, x.as_ptr(), 8, 8, 0.0, y.as_mut_ptr(), 8) }
        };
        assert_eq!(status, 0);
    }
}

/// Neighbours within one step on an m^3 grid (7 or 27 points), scrambled entries for `wind` > 0 (not symmetric).
fn grid(m: i64, points: usize, wind: f64) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let (mut start, mut col, mut val) = (vec![0], vec![], vec![]);
    for (z, y, x) in (0..m * m * m).map(|i| (i / (m * m), i / m % m, i % m)) {
        for (dz, dy, dx) in (0..27i64).map(|s| (s / 9 - 1, s / 3 % 3 - 1, s % 3 - 1)) {
            let far = dz.abs() + dy.abs() + dx.abs();
            if (points == 7 && far > 1) || [z + dz, y + dy, x + dx].iter().any(|v| !(0..m).contains(v)) { continue }
            col.push(((z + dz) * m * m + (y + dy) * m + x + dx) as u32);
            val.push(if far == 0 { points as f64 - 1.0 } else { -1.0 + wind * dx as f64 });
        }
        start.push(col.len());
    }
    (start, col, val)
}

/// Best times of both sides over alternating rounds: a busy host then disturbs both alike.
fn duel(rounds: usize, mut mkl: impl FnMut(), mut own: impl FnMut()) -> (f64, f64) {
    let time = |f: &mut dyn FnMut()| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() };
    (0..rounds).fold((f64::INFINITY, f64::INFINITY), |(m, o), _| (m.min(time(&mut mkl)), o.min(time(&mut own))))
}

/// Runs inside a pinned child process.
pub fn run(threads: usize) {
    // SAFETY: nothing else uses MKL yet.
    unsafe { Lib::mkl().set_threads(threads) }
    let set = Settings { tol: 1e-10, ..Settings::default() };
    let all = Settings { whole: true, ..set };
    for (name, m, points, wind) in [("7-point", 100, 7, 0.0), ("27-point", 80, 27, 0.0), ("7-point, wind", 100, 7, 0.5)] {
        // One core gets a smaller grid, still beyond the caches, to keep the run short.
        let (start, col, val) = grid(if threads == 1 { m * 2 / 3 } else { m }, points, wind);
        let (n, mkl) = (start.len() - 1, Mkl::new(&start, &col, &val));
        let a = Csr::new(n, n, start, col, val).unwrap();
        let b: Vec<f64> = (0..n * 8).map(|i| ((i * 2654435761) % 1000003) as f64 / 500001.5 - 1.0).collect();
        let (mut y, mut w) = (vec![0.0; n * 8], vec![0.0; n * 8]);
        for k in [1, 8] {
            let (tm, tb) = duel(30, || mkl.mul(k, &b, &mut y[..n * k]), || a.mul(k, &b[..n * k], &mut w[..n * k]));
            assert!(y[..n * k].iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-12));
            let rate = 2.0 * (a.stored() * k) as f64 / 1e9;
            println!("SPARSE\t{name}\tproduct, {k} vectors\t{threads}\t{:.2}\t{:.2}\t{:.2}", rate / tm, rate / tb, tm / tb);
        }
        let inverse = vec![1.0 / (points as f64 - 1.0); n];
        for nrhs in [1, 8] {
            let (b, mut steps) = (&b[..n * nrhs], (0, 0));
            let product = |_, k, x: &[f64], y: &mut [f64]| mkl.mul(k, x, y);
            let (tm, tb) = duel(if nrhs == 1 { 5 } else { 2 }, || {
                let r = if wind == 0.0 { cg(n, nrhs, &product, Precond::Diagonal(&inverse), b, &all).1 } else { bicgstab(n, nrhs, &product, b, &all).1 };
                assert!(r.converged, "{r:?}");
                steps.0 = r.steps;
            }, || {
                let r = a.solve(nrhs, b, &set).1;
                assert!(r.converged, "{r:?}");
                steps.1 = r.steps;
            });
            println!("SPARSE\t{name}\tsolve {nrhs}, {} and {} steps\t{threads}\t{tm:.3}\t{tb:.3}\t{:.2}", steps.0, steps.1, tm / tb);
        }
    }
}
