//! Cholesky reduction of real symmetric or complex Hermitian definite pairs.
use super::decompose;
use crate::number::{Number, Z};
use crate::{Diag::NonUnit, Layout, Uplo};

pub(crate) struct Generalized<W> {
    pub factor: Vec<W>,
    pub completed: usize,
    pub eigen: Result<(Vec<f64>, Option<Vec<W>>), usize>,
}

pub(crate) fn reduce<W: Number>(
    itype: usize, uplo: Uplo, vectors: bool, n: usize,
    read_a: impl Fn(usize, usize) -> W, read_b: impl Fn(usize, usize) -> W,
) -> Generalized<W> {
    let len = n.checked_mul(n).expect("bismuth generalized eigen: matrix size overflow");
    let mut factor = vec![W::default(); len];
    let lower = |read: &dyn Fn(usize, usize) -> W, i, j| if uplo == Uplo::Lower { read(i, j) } else { read(j, i).conj() };
    for j in 0..n { for i in j..n { factor[i+j*n] = lower(&read_b, i, j); } }
    if let Err(pivot) = W::cholesky(n, &mut factor) {
        return Generalized { factor, completed: pivot, eigen: Err(n + pivot + 1) };
    }

    let mut a = vec![W::default(); len];
    for j in 0..n { for i in j..n {
        let x = lower(&read_a, i, j);
        a[i+j*n] = x;
        if i != j { a[j+i*n] = x.conj(); }
    } }
    let mut t = vec![W::default(); len];
    if itype == 1 {
        // With F for the factor, F⁻¹ A F⁻ᴴ = F⁻¹ (F⁻¹ A)ᴴ.
        W::solve(Uplo::Lower, false, NonUnit, n, &factor, n, &mut a, n, n);
        for j in 0..n { for i in 0..n { t[i+j*n] = a[j+i*n].conj(); } }
        W::solve(Uplo::Lower, false, NonUnit, n, &factor, n, &mut t, n, n);
    } else {
        W::product(true, n, n, n, 1.0, &factor, n, &a, n, 0.0, &mut t, n);
        W::product(false, n, n, n, 1.0, &t, n, &factor, n, 0.0, &mut a, n);
        std::mem::swap(&mut a, &mut t);
    }
    let eigen = decompose(n, Uplo::Lower, vectors, |i,j| if i == j { t[i+j*n].real() } else { t[i+j*n] }).map(|(values, basis)| (values, basis.map(|mut v| {
        if itype == 3 {
            W::product(false, n, n, n, 1.0, &factor, n, &v, n, 0.0, &mut a, n);
            a
        } else {
            W::solve(Uplo::Lower, true, NonUnit, n, &factor, n, &mut v, n, n);
            v
        }
    })));
    Generalized { factor, completed: n, eigen }
}

pub(crate) fn factor_cells<W: Number>(n: usize, uplo: Uplo, result: &Generalized<W>) -> impl Iterator<Item = (usize, usize, W)> + '_ {
    (0..n).flat_map(move |j| (j..n)
        .filter(move |&i| j < result.completed || (i == j && j == result.completed))
        .map(move |i| {
            let x = result.factor[i+j*n];
            if uplo == Uplo::Lower { (i, j, x) } else { (j, i, x.conj()) }
        }))
}

fn generalized<T, W: Number, R: Copy>(
    layout: Layout, itype: usize, up: Uplo, vectors: bool, n: usize, a: &mut [T], lda: usize,
    b: &mut [T], ldb: usize, w: &mut [R], read: impl Fn(&T,bool) -> W, write: fn(W) -> T, real: fn(f64) -> R,
) -> Result<(), usize> {
    assert!((1..=3).contains(&itype) && lda >= n.max(1) && ldb >= n.max(1), "bismuth generalized eigen: invalid type or stride");
    if n == 0 { return Ok(()) }
    let valid = |ld: usize, len| ld.checked_mul(n-1).and_then(|v| v.checked_add(n)).is_some_and(|v| len >= v);
    assert!(valid(lda,a.len()) && valid(ldb,b.len()) && w.len() >= n, "bismuth generalized eigen: short matrix or output");
    let pos = |i, j, ld| if layout == Layout::RowMajor { i*ld+j } else { j*ld+i };
    let result = reduce(itype, up, vectors, n, |i,j| read(&a[pos(i,j,lda)], i == j), |i,j| read(&b[pos(i,j,ldb)], i == j));
    for (i,j,x) in factor_cells(n, up, &result) { b[pos(i,j,ldb)] = write(x); }
    let (values, basis) = result.eigen?;
    for (dst, src) in w.iter_mut().zip(values) { *dst = real(src); }
    if let Some(v) = basis { for j in 0..n { for i in 0..n { a[pos(i,j,lda)] = write(v[i+j*n]); } } }
    Ok(())
}

macro_rules! gen {
    ($name:ident, $t:ty, $r:ty, $read:expr, $write:expr) => {
        /// Generalized definite eigensolver: type 1 is A x = λ B x, type 2
        /// is A B x = λ x, and type 3 is B A x = λ x. B must be positive
        /// definite. A receives eigenvectors in columns when requested;
        /// the selected triangle of B receives the Cholesky factor.
        /// A positive error follows LAPACK's convergence/pivot convention.
        ///
        /// # Panics
        /// On an unsupported type, invalid stride, or short matrix or eigenvalue slice.
        pub fn $name(layout: Layout, itype: usize, up: Uplo, vectors: bool, n: usize, a: &mut [$t], lda: usize,
                     b: &mut [$t], ldb: usize, w: &mut [$r]) -> Result<(), usize> {
            generalized(layout, itype, up, vectors, n, a, lda, b, ldb, w, $read, $write, |x| x as $r)
        }
    };
}
gen!(ssygv, f32, f32, |x, _| f64::from(*x), |x| x as f32);
gen!(dsygv, f64, f64, |x, _| *x, |x| x);
gen!(chegv, [f32; 2], f32, |x, d| [f64::from(x[0]), if d { 0.0 } else { f64::from(x[1]) }], |x: Z| x.map(|v| v as f32));
gen!(zhegv, [f64; 2], f64, |x, d| [x[0], if d { 0.0 } else { x[1] }], |x| x);
