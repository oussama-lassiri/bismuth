//! Opt-in suite `sparse`: products and complete solves against Intel oneMKL on the same arrays. MKL's product gets its own
//! analysis step (hints and optimize) and `Csr::prepare` is used on our side, both untimed. Solves are timed with everything
//! they need: `Csr::solve` against MKL's direct solver PARDISO, both to a residual of at most 1e-10.
use bismuth::dl::Lib;
use bismuth::iterative::{residuals, Settings};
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
type Destroy = unsafe extern "C" fn(Handle) -> i32;

/// The arrays outlive the handle, which MKL keeps pointing into them.
struct Mkl { mv: Mv, mm: Mm, destroy: Destroy, one: usize, eight: usize, n: usize, _start: Vec<i32>, _col: Vec<i32>, _val: Vec<f64> }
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
            Mkl { mv: lib.sym("mkl_sparse_d_mv"), mm: lib.sym("mkl_sparse_d_mm"), destroy: lib.sym("mkl_sparse_destroy"), one: make(false), eight: make(true), n, _start: start, _col: col, _val: val }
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

/// Frees both handles before the arrays they point into go.
impl Drop for Mkl {
    fn drop(&mut self) {
        for handle in [self.one, self.eight] {
            // SAFETY: both handles came from `mkl_sparse_d_create_csr`, are used by nothing else and are destroyed once.
            let status = unsafe { (self.destroy)(handle as Handle) };
            assert_eq!(status, 0, "mkl_sparse_destroy");
        }
    }
}

/// Solves `A X = B` with MKL's direct sparse solver PARDISO, analysis and factorization included.
fn pardiso(symmetric: bool, start: &[usize], col: &[u32], val: &[f64], nrhs: usize, b: &[f64], x: &mut [f64]) {
    type Solve = unsafe extern "C" fn(*mut usize, *const i32, *const i32, *const i32, *const i32, *const i32, *const f64, *const i32, *const i32,
        *mut i32, *const i32, *mut i32, *const i32, *mut f64, *mut f64, *mut i32);
    let n = start.len() - 1;
    let (mut ia, mut ja, mut a) = (vec![1], Vec::new(), Vec::new());
    for i in 0..n { // of a symmetric matrix it takes the upper triangle, counted from 1
        for e in (start[i]..start[i + 1]).filter(|&e| !symmetric || col[e] as usize >= i) { ja.push(col[e] as i32 + 1); a.push(val[e]) }
        ia.push(ja.len() as i32 + 1);
    }
    let (mut memory, mut perm, mut b) = ([0usize; 64], vec![0; n], b.to_vec());
    let mut iparm = [0; 64];
    iparm[..2].copy_from_slice(&[1, 3]); // own settings: parallel nested dissection
    if symmetric { iparm[23] = 1 } else { iparm[9] = 13; iparm[10] = 1; iparm[12] = 1 } // faster factorization, or safe pivots
    iparm[7] = 2; // refinement steps
    for phase in [13, -1] { // everything, then free the memory
        let mut error = 0;
        // SAFETY: LP64 prototype of `pardiso`; the arrays describe an n x n matrix, and b and x hold n * nrhs numbers.
        unsafe { Lib::mkl().sym::<Solve>("pardiso")(memory.as_mut_ptr(), &1, &1, &if symmetric { 2 } else { 11 }, &phase, &(n as i32), a.as_ptr(), ia.as_ptr(), ja.as_ptr(),
            perm.as_mut_ptr(), &(nrhs as i32), iparm.as_mut_ptr(), &0, b.as_mut_ptr(), x.as_mut_ptr(), &mut error) }
        assert_eq!(error, 0, "pardiso");
    }
}

/// Diffusion with some wind on nx * ny * nz cells, coupled to 7 or 27 neighbours, fixed values outside. With `varied`, every
/// cube of 8^3 cells conducts well or a thousand times worse.
fn grid(size: [i64; 3], points: usize, wind: f64, varied: bool) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let [nx, ny, nz] = size;
    let conducts = |x: i64, y: i64, z: i64| if varied && (((z / 8) * 10007 + (y / 8) * 101 + x / 8) * 2654435761) >> 7 & 1 == 0 { 1000.0 } else { 1.0 };
    let (mut start, mut col, mut val) = (vec![0], vec![], vec![]);
    for (z, y, x) in (0..nx * ny * nz).map(|i| (i / (nx * ny), i / nx % ny, i % nx)) {
        let (at, here) = (col.len(), conducts(x, y, z));
        let (mut sum, mut centre) = (0.0, 0);
        for (dz, dy, dx) in (0..27i64).map(|s| (s / 9 - 1, s / 3 % 3 - 1, s % 3 - 1)) {
            let (far, to) = (dz.abs() + dy.abs() + dx.abs(), [x + dx, y + dy, z + dz]);
            if (points == 7 && far > 1) || nz == 1 && dz != 0 { continue }
            let inside = to.iter().zip(size).all(|(v, m)| (0..m).contains(v));
            let there = if inside { conducts(to[0], to[1], to[2]) } else { here };
            let couple = if far == 0 { 0.0 } else { 2.0 * here * there / (here + there) };
            sum += couple;
            if !inside { continue }
            if far == 0 { centre = val.len() }
            col.push((to[2] * nx * ny + to[1] * nx + to[0]) as u32);
            val.push(-couple * (1.0 - wind * dx as f64));
        }
        val[centre] = sum;
        assert!(at < col.len());
        start.push(col.len());
    }
    (start, col, val)
}

/// Best times of both sides over alternating rounds: a busy host then disturbs both alike. Each goes first in turn.
fn duel(rounds: usize, mut mkl: impl FnMut(), mut own: impl FnMut()) -> (f64, f64) {
    let time = |f: &mut dyn FnMut()| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() };
    (0..rounds).fold((f64::INFINITY, f64::INFINITY), |(m, o), round| {
        if round % 2 == 0 {
            let first = time(&mut mkl);
            (m.min(first), o.min(time(&mut own)))
        } else {
            let first = time(&mut own);
            (m.min(time(&mut mkl)), o.min(first))
        }
    })
}

fn numbers(n: usize) -> Vec<f64> { (0..n).map(|i| ((i * 2654435761) % 1000003) as f64 / 500001.5 - 1.0).collect() }

/// Runs inside a pinned child process.
pub fn run(threads: usize) {
    // SAFETY: nothing else uses MKL yet.
    unsafe { Lib::mkl().set_threads(threads) }
    // One core gets smaller grids, still beyond the caches, to keep the run short.
    let cube = |m: i64| [if threads == 1 { m * 2 / 3 } else { m }; 3];
    for (name, size, points, varied) in [("7-point", cube(100), 7, false), ("7-point, varied", cube(100), 7, true), ("27-point", cube(80), 27, false), ("27-point, varied", cube(64), 27, true)] {
        let (start, col, val) = grid(size, points, 0.0, varied);
        let (n, mkl) = (start.len() - 1, Mkl::new(&start, &col, &val));
        let a = Csr::new(n, n, start, col, val).unwrap();
        let (b, quick) = (numbers(n * 8), a.prepare());
        let (mut y, mut w) = (vec![0.0; n * 8], vec![0.0; n * 8]);
        for k in [1, 8] {
            let (tm, tb) = duel(30, || mkl.mul(k, &b, &mut y[..n * k]), || quick.mul(k, &b[..n * k], &mut w[..n * k]));
            assert!(y[..n * k].iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-9));
            let rate = 2.0 * (a.stored() * k) as f64 / 1e9;
            println!("SPARSE\t{name}\tproduct, {k} vectors\t{threads}\t{:.2}\t{:.2}\t{:.2}", rate / tm, rate / tb, tm / tb);
        }
    }
    let set = Settings { tol: 1e-10, ..Settings::default() };
    let flat = if threads == 1 { [500, 500, 1] } else { [1000, 1000, 1] };
    for (name, size, wind, varied) in [("flat grid", flat, 0.0, false), ("flat grid, varied", flat, 0.0, true), ("flat grid, wind", flat, 0.3, false), ("cube", cube(48), 0.0, false), ("cube, varied", cube(48), 0.0, true)] {
        let (start, col, val) = grid(size, 7, wind, varied);
        let n = start.len() - 1;
        let a = Csr::new(n, n, start.clone(), col.clone(), val.clone()).unwrap();
        for nrhs in [1, 8] {
            let (b, mut x, mut ours, mut steps) = (numbers(n * nrhs), vec![0.0; n * nrhs], Vec::new(), 0);
            let (tm, tb) = duel(2, || pardiso(wind == 0.0, &start, &col, &val, nrhs, &b, &mut x), || {
                let (solution, r, _) = a.solve(nrhs, &b, &set);
                assert!(r.converged, "{r:?}");
                (ours, steps) = (solution, r.steps);
            });
            // Both solutions are measured here: neither side's own word counts.
            for (name, x) in [("PARDISO", &x), ("Bismuth", &ours)] {
                let reached = residuals(n, nrhs, &|r, k, x, y| a.mul_rows(r, k, x, y), &b, x);
                assert!(reached.iter().all(|&r| r <= 1e-10), "{name} reached {reached:?}");
            }
            println!("SPARSE\t{name}, {n}\tsolve {nrhs}, {steps} steps\t{threads}\t{tm:.3}\t{tb:.3}\t{:.2}", tm / tb);
        }
    }
}
