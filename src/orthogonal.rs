//! Unblocked LAPACK-format Householder QR/LQ and full-rank least squares.
//! Matrices are column-major with minimal backing lengths; padding is untouched.

use crate::CTranspose;
mod reflector;
mod least_squares;

type Z = [f64; 2];
type Codec<T> = (fn(T) -> Z, fn(Z) -> T);
const R32: Codec<f32> = (|x| [x as f64, 0.0], |x| x[0] as f32);
const R64: Codec<f64> = (|x| [x, 0.0], |x| x[0]);
const C32: Codec<[f32; 2]> = (|x| x.map(f64::from), |x| x.map(|v| v as f32));
const C64: Codec<Z> = (|x| x, |x| x);
const ZERO: Z = [0.0, 0.0];
const ONE: Z = [1.0, 0.0];

fn check(len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::orthogonal: invalid leading dimension");
    if rows != 0 && cols != 0 {
        assert!(ld.checked_mul(cols - 1).and_then(|x| x.checked_add(rows)).is_some_and(|x| x <= len),
                "bismuth::orthogonal: matrix slice too short");
    }
}

fn conj([re, im]: Z) -> Z { [re, -im] }

/// The packed QR view of A or its adjoint (for LQ).
struct Qr {
    rows: usize,
    cols: usize,
    data: Vec<Z>,
}

impl Qr {
    fn new<T: Copy>(lq: bool, m: usize, n: usize, a: &[T], lda: usize, get: fn(T) -> Z) -> Self {
        let (rows, cols) = if lq { (n, m) } else { (m, n) };
        let mut data = vec![ZERO; rows * cols];
        for j in 0..cols {
            for i in 0..rows {
                data[i + j * rows] = if lq { conj(get(a[j + i * lda])) } else { get(a[i + j * lda]) };
            }
        }
        Self { rows, cols, data }
    }

    fn store<T>(&self, lq: bool, a: &mut [T], lda: usize, put: fn(Z) -> T) {
        for j in 0..self.cols {
            for i in 0..self.rows {
                let v = self.data[i + j * self.rows];
                if lq { a[j + i * lda] = put(conj(v)); } else { a[i + j * lda] = put(v); }
            }
        }
    }
}

macro_rules! orthogonal {
    ($qr:ident, $lq:ident, $make_qr:ident, $make_lq:ident, $gels:ident, $t:ty, $codec:expr) => {
        /// Factors A = Q R in place, storing R above the diagonal and LAPACK Householder vectors below it.
        pub fn $qr(m: usize, n: usize, a: &mut [$t], lda: usize, tau: &mut [$t]) {
            factor(false, m, n, a, lda, tau, $codec);
        }

        /// Factors A = L Q in place, storing L below the diagonal and LAPACK Householder vectors above it.
        pub fn $lq(m: usize, n: usize, a: &mut [$t], lda: usize, tau: &mut [$t]) {
            factor(true, m, n, a, lda, tau, $codec);
        }

        /// Replaces the reflector data with the first n columns of Q (m >= n >= k).
        pub fn $make_qr(m: usize, n: usize, k: usize, a: &mut [$t], lda: usize, tau: &[$t]) {
            form(false, m, n, k, a, lda, tau, $codec);
        }

        /// Replaces the reflector data with the first m rows of Q (n >= m >= k).
        pub fn $make_lq(m: usize, n: usize, k: usize, a: &mut [$t], lda: usize, tau: &[$t]) {
            form(true, m, n, k, a, lda, tau, $codec);
        }

        /// Solves a full-rank least-squares or minimum-norm problem in place. B has max(m,n)
        /// rows and only RHS rows of op(A) are read; A is overwritten by its QR or LQ factors.
        /// Returns the zero-based index of an exactly zero triangular diagonal.
        pub fn $gels(trans: CTranspose, m: usize, n: usize, nrhs: usize, a: &mut [$t], lda: usize,
                     b: &mut [$t], ldb: usize) -> Result<(), usize> {
            least_squares::gels(trans, m, n, nrhs, a, lda, b, ldb, $codec)
        }
    };
}

fn factor<T: Copy>(lq: bool, m: usize, n: usize, a: &mut [T], lda: usize, tau: &mut [T], (get, put): Codec<T>) {
    check(a.len(), lda, m, n);
    let k = m.min(n);
    assert!(tau.len() >= k);
    if k == 0 { return }
    let mut qr = Qr::new(lq, m, n, a, lda, get);
    let reflectors = qr.factor();
    qr.store(lq, a, lda, put);
    for (dst, src) in tau.iter_mut().zip(reflectors) { *dst = put(src); }
}

fn form<T: Copy>(lq: bool, m: usize, n: usize, k: usize, a: &mut [T], lda: usize, tau: &[T], (get, put): Codec<T>) {
    check(a.len(), lda, m, n);
    let (rows, cols) = if lq { (n, m) } else { (m, n) };
    assert!(rows >= cols && cols >= k && tau.len() >= k);
    if cols == 0 { return }
    let (m_ref, n_ref) = if lq { (k, n) } else { (m, k) };
    let qr = Qr::new(lq, m_ref, n_ref, a, lda, get);
    let tau: Vec<_> = tau[..k].iter().copied().map(get).collect();
    let mut q = Qr { rows, cols, data: vec![ZERO; rows * cols] };
    for j in 0..cols { q.data[j * rows + j] = ONE; }
    qr.apply_q(false, &tau, &mut q.data, rows, cols);
    q.store(lq, a, lda, put);
}

orthogonal!(sgeqrf, sgelqf, sorgqr, sorglq, sgels, f32, R32);
orthogonal!(dgeqrf, dgelqf, dorgqr, dorglq, dgels, f64, R64);
orthogonal!(cgeqrf, cgelqf, cungqr, cunglq, cgels, [f32; 2], C32);
orthogonal!(zgeqrf, zgelqf, zungqr, zunglq, zgels, Z, C64);
