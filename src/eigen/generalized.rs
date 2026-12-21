//! Cholesky reduction of real symmetric or complex Hermitian definite pairs.
use super::{decompose, Complex};
use crate::{CTranspose::{ConjTrans, NoTrans}, Diag::NonUnit, Layout, Side::{Left, Right}, Uplo, zgemm, zpotrf, ztrsm};
use Layout::ColMajor;

const ONE: Complex = [1.0, 0.0];
const ZERO: Complex = [0.0; 2];

pub(crate) struct Generalized {
    pub factor: Vec<Complex>,
    pub completed: usize,
    pub eigen: Result<(Vec<f64>, Option<Vec<Complex>>), usize>,
}

pub(crate) fn reduce(
    itype: usize, uplo: Uplo, vectors: bool, n: usize,
    read_a: impl Fn(usize, usize) -> Complex, read_b: impl Fn(usize, usize) -> Complex,
) -> Generalized {
    let len = n.checked_mul(n).expect("bismuth generalized eigen: matrix size overflow");
    let mut factor = vec![ZERO; len];
    let lower = |read: &dyn Fn(usize, usize) -> Complex, i, j| if uplo == Uplo::Lower { read(i, j) }
        else { let [r, x] = read(j, i); [r, -x] };
    for j in 0..n { for i in j..n { factor[i+j*n] = lower(&read_b, i, j); } }
    if let Err(pivot) = zpotrf(Uplo::Lower, n, &mut factor, n) {
        return Generalized { factor, completed: pivot, eigen: Err(n + pivot + 1) };
    }

    let mut a = vec![ZERO; len];
    for j in 0..n { for i in j..n {
        let [r, x] = lower(&read_a, i, j);
        a[i+j*n] = [r, x];
        if i != j { a[j+i*n] = [r, -x]; }
    } }
    if itype == 1 {
        ztrsm(ColMajor, Left, Uplo::Lower, NoTrans, NonUnit, n, n, ONE, &factor, n, &mut a, n);
        ztrsm(ColMajor, Right, Uplo::Lower, ConjTrans, NonUnit, n, n, ONE, &factor, n, &mut a, n);
    } else {
        let mut t = vec![ZERO; len];
        zgemm(ColMajor, ConjTrans, NoTrans, n, n, n, ONE, &factor, n, &a, n, ZERO, &mut t, n);
        zgemm(ColMajor, NoTrans, NoTrans, n, n, n, ONE, &t, n, &factor, n, ZERO, &mut a, n);
    }
    let eigen = decompose(n, Uplo::Lower, vectors, |i,j| {
        let [r, x] = a[i+j*n];
        [r, if i == j { 0.0 } else { x }]
    }).map(|(values, basis)| (values, basis.map(|mut v| {
        if itype == 3 {
            zgemm(ColMajor, NoTrans, NoTrans, n, n, n, ONE, &factor, n, &v, n, ZERO, &mut a, n);
            a
        } else {
            ztrsm(ColMajor, Left, Uplo::Lower, ConjTrans, NonUnit, n, n, ONE, &factor, n, &mut v, n);
            v
        }
    })));
    Generalized { factor, completed: n, eigen }
}

pub(crate) fn factor_cells(n: usize, uplo: Uplo, result: &Generalized) -> impl Iterator<Item = (usize, usize, Complex)> + '_ {
    (0..n).flat_map(move |j| (j..n)
        .filter(move |&i| j < result.completed || (i == j && j == result.completed))
        .map(move |i| {
            let [r, x] = result.factor[i+j*n];
            if uplo == Uplo::Lower { (i, j, [r, x]) } else { (j, i, [r, -x]) }
        }))
}

fn generalized<T, R: Copy>(
    layout: Layout, itype: usize, up: Uplo, vectors: bool, n: usize, a: &mut [T], lda: usize,
    b: &mut [T], ldb: usize, w: &mut [R], read: impl Fn(&T,bool) -> Complex, write: fn(Complex) -> T, real: fn(f64) -> R,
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
gen!(ssygv, f32, f32, |x, _| [f64::from(*x), 0.0], |x| x[0] as f32);
gen!(dsygv, f64, f64, |x, _| [*x, 0.0], |x| x[0]);
gen!(chegv, [f32; 2], f32, |x, d| [f64::from(x[0]), if d { 0.0 } else { f64::from(x[1]) }], |x| x.map(|v| v as f32));
gen!(zhegv, [f64; 2], f64, |x, d| [x[0], if d { 0.0 } else { x[1] }], |x| x);
