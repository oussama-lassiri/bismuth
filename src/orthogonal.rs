//! LAPACK-format Householder QR/LQ and full-rank least squares.
//! Matrices are column-major with minimal backing lengths; padding is untouched.

use crate::CTranspose;
mod reflector;
mod least_squares;

use crate::number::{Number, Z};

type Codec<T, W> = (fn(T) -> W, fn(W) -> T);
const R32: Codec<f32, f64> = (f64::from, |x| x as f32);
const R64: Codec<f64, f64> = (|x| x, |x| x);
const C32: Codec<[f32; 2], Z> = (|x| x.map(f64::from), |x| x.map(|v| v as f32));
const C64: Codec<Z, Z> = (|x| x, |x| x);

fn check(len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::orthogonal: invalid leading dimension");
    if rows != 0 && cols != 0 {
        assert!(ld.checked_mul(cols - 1).and_then(|x| x.checked_add(rows)).is_some_and(|x| x <= len),
                "bismuth::orthogonal: matrix slice too short");
    }
}

/// The packed QR view of A or its adjoint (for LQ).
pub(crate) struct Qr<W> {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<W>,
    /// The T of each leading block of reflectors for which the factorization needed one.
    pub(crate) t: Vec<Vec<W>>,
}

impl<W: Number> Qr<W> {
    fn new<T: Copy>(lq: bool, m: usize, n: usize, a: &[T], lda: usize, get: fn(T) -> W) -> Self {
        let (rows, cols) = if lq { (n, m) } else { (m, n) };
        let mut data = vec![W::default(); rows * cols];
        for j in 0..cols {
            for i in 0..rows {
                data[i + j * rows] = if lq { get(a[j + i * lda]).conj() } else { get(a[i + j * lda]) };
            }
        }
        Self { rows, cols, data, t: Vec::new() }
    }

    fn store<T>(&self, lq: bool, a: &mut [T], lda: usize, put: fn(W) -> T) {
        for j in 0..self.cols {
            for i in 0..self.rows {
                let v = self.data[i + j * self.rows];
                if lq { a[j + i * lda] = put(v.conj()); } else { a[i + j * lda] = put(v); }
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

fn factor<T: Copy, W: Number>(lq: bool, m: usize, n: usize, a: &mut [T], lda: usize, tau: &mut [T], (get, put): Codec<T, W>) {
    check(a.len(), lda, m, n);
    let k = m.min(n);
    assert!(tau.len() >= k);
    if k == 0 { return }
    let mut qr = Qr::new(lq, m, n, a, lda, get);
    let reflectors = qr.factor();
    qr.store(lq, a, lda, put);
    for (dst, src) in tau.iter_mut().zip(reflectors) { *dst = put(src); }
}

fn form<T: Copy, W: Number>(lq: bool, m: usize, n: usize, k: usize, a: &mut [T], lda: usize, tau: &[T], (get, put): Codec<T, W>) {
    check(a.len(), lda, m, n);
    let (rows, cols) = if lq { (n, m) } else { (m, n) };
    assert!(rows >= cols && cols >= k && tau.len() >= k);
    if cols == 0 { return }
    let (m_ref, n_ref) = if lq { (k, n) } else { (m, k) };
    let qr = Qr::new(lq, m_ref, n_ref, a, lda, get);
    let tau: Vec<_> = tau[..k].iter().copied().map(get).collect();
    let mut q = Qr { rows, cols, data: vec![W::default(); rows * cols], t: Vec::new() };
    for j in 0..cols { q.data[j * rows + j] = W::ONE; }
    qr.apply_q(false, true, &tau, &mut q.data, rows, cols);
    q.store(lq, a, lda, put);
}

orthogonal!(sgeqrf, sgelqf, sorgqr, sorglq, sgels, f32, R32);
orthogonal!(dgeqrf, dgelqf, dorgqr, dorglq, dgels, f64, R64);
orthogonal!(cgeqrf, cgelqf, cungqr, cunglq, cgels, [f32; 2], C32);
orthogonal!(zgeqrf, zgelqf, zungqr, zunglq, zgels, Z, C64);
