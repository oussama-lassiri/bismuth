//! Bunch–Kaufman diagonal pivoting for symmetric/Hermitian indefinite matrices.
//! Factors use LAPACK's triangle and signed, one-based IPIV convention.
mod factor;
mod solve;
pub(crate) use self::factor::factor;
pub(crate) use self::solve::solve;

use crate::Uplo;
use crate::number::{Number, Z};

fn scaled_block<W: Number>(a: f64, b: W, d: f64) -> (f64, f64, W, f64, f64) {
    let [re, im] = b.pair();
    let scale = a.abs().max(d.abs()).max(re.abs()).max(im.abs());
    let (a, d, b) = (a/scale, d/scale, b.map(|x| x/scale));
    let [re, im] = b.pair();
    let det = a*d - (re*re + im*im);
    (a, d, b, scale, det)
}

fn block<W: Number>(a: f64, b: W, d: f64, rhs: [W; 2], adjoint: bool) -> [W; 2] {
    let (a, d, b, scale, det) = scaled_block(a,b,d);
    let rhs = rhs.map(|z| z.map(|x| x/scale));
    let b = if adjoint { b.conj() } else { b };
    [rhs[0].map(|x| d*x).add(rhs[1].mul(b).neg()).map(|x| x/det),
     rhs[1].map(|x| a*x).add(rhs[0].mul(b.conj()).neg()).map(|x| x/det)]
}

/// Reversing both indices maps an upper factorization to the same lower-order
/// traversal without transposing the logical matrix or conjugating it twice.
pub(crate) fn index(n: usize, up: Uplo, i: usize) -> usize {
    if up == Uplo::Lower { i } else { n - 1 - i }
}

pub(crate) fn packed<W: Number>(n: usize, read: impl Fn(usize, usize) -> W) -> Vec<W> {
    let mut a = vec![W::default(); n*n];
    for j in 0..n { for i in j..n { a[i+j*n] = read(i,j); } }
    a
}

fn min_len(n: usize, cols: usize, ld: usize) -> usize {
    assert!(ld >= n.max(1), "bismuth indefinite solve: invalid leading dimension");
    if n == 0 || cols == 0 { 0 } else {
        ld.checked_mul(cols-1).and_then(|v| v.checked_add(n)).expect("bismuth indefinite solve: matrix extent overflow")
    }
}

macro_rules! typed {
    ($rf:ident, $rs:ident, $sv:ident, $t:ty, $read:expr, $write:expr) => {
        /// Factor the selected triangle into LAPACK's pivoted LDLᴴ format.
        /// A positive one-based pivot records a 1×1 block. Equal negative
        /// entries in neighboring slots record a 2×2 block and the absolute
        /// value identifies the interchanged row. An error is the one-based
        /// index of a singular pivot.
        pub fn $rf(up: Uplo, n: usize, a: &mut [$t], ld: usize, ipiv: &mut [isize]) -> Result<(), usize> {
            assert!(a.len() >= min_len(n,n,ld) && ipiv.len() >= n, "bismuth indefinite factor: short storage");
            let pos = |i,j| index(n,up,i) + index(n,up,j)*ld;
            let mut work = packed(n, |i,j| ($read)(&a[pos(i,j)], i == j));
            let status = factor(n, up, &mut work, &mut ipiv[..n]);
            for j in 0..n { for i in j..n { a[pos(i,j)] = ($write)(work[i+j*n]); } }
            status
        }

        /// Solve using the matching factorization in LAPACK's triangle/pivot format.
        pub fn $rs(up: Uplo, n: usize, rhs: usize, a: &[$t], ld: usize, ipiv: &[isize], b: &mut [$t], ldb: usize) -> Result<(), usize> {
            assert!(a.len() >= min_len(n,n,ld) && b.len() >= min_len(n,rhs,ldb) && ipiv.len() >= n, "bismuth indefinite solve: short storage");
            if n == 0 || rhs == 0 { return Ok(()) }
            let factor = packed(n, |i,j| ($read)(&a[index(n,up,i)+index(n,up,j)*ld], i == j));
            let mut work = vec![Default::default(); n*rhs];
            for j in 0..rhs { for i in 0..n { work[i+j*n] = ($read)(&b[index(n,up,i)+j*ldb], false); } }
            // SAFETY: `factor` holds n columns of n values.
            unsafe { solve(n, up, factor.as_ptr(), n, &ipiv[..n], &mut work)? };
            for j in 0..rhs { for i in 0..n { b[index(n,up,i)+j*ldb] = ($write)(work[i+j*n]); } }
            Ok(())
        }

        /// Factor and solve a symmetric or Hermitian indefinite system in place.
        pub fn $sv(up: Uplo, n: usize, rhs: usize, a: &mut [$t], ld: usize, ipiv: &mut [isize], b: &mut [$t], ldb: usize) -> Result<(), usize> {
            assert!(b.len() >= min_len(n,rhs,ldb), "bismuth indefinite solve: short RHS");
            $rf(up,n,a,ld,ipiv)?;
            $rs(up,n,rhs,a,ld,ipiv,b,ldb)
        }
    };
}
typed!(ssytrf, ssytrs, ssysv, f32, |x: &f32,_| f64::from(*x), |x: f64| x as f32);
typed!(dsytrf, dsytrs, dsysv, f64, |x: &f64,_| *x, |x: f64| x);
typed!(chetrf, chetrs, chesv, [f32;2], |x: &[f32;2],d| [f64::from(x[0]),if d {0.0} else {f64::from(x[1])}], |x: Z| x.map(|v| v as f32));
typed!(zhetrf, zhetrs, zhesv, [f64;2], |x: &[f64;2],d| [x[0],if d {0.0} else {x[1]}], |x: Z| x);
