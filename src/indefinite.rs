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

/// The first pivot block, in the order of the elimination, that cannot be divided by, as `factor` reports it. A factor
/// that was rounded to single precision can have one that the factorization in double precision did not have.
pub(crate) fn unusable<W: Number>(n: usize, up: Uplo, ipiv: &[isize], read: impl Fn(usize, usize) -> W) -> Option<usize> {
    let mut k = 0;
    while k < n {
        let second = (ipiv[index(n,up,k)] < 0).then(|| (read(k+1,k), read(k+1,k+1).pair()[0]));
        if !factor::usable(read(k,k).pair()[0], second) { return Some(index(n,up,k)+1) }
        k += 1 + usize::from(second.is_some());
    }
    None
}

macro_rules! typed {
    ($rf:ident, $rs:ident, $sv:ident, $t:ty, $read:expr, $write:expr) => {
        /// Factor the selected triangle into LAPACK's pivoted LDLᴴ format.
        /// A positive one-based pivot records a 1×1 block. Equal negative
        /// entries in neighboring slots record a 2×2 block and the absolute
        /// value identifies the interchanged row. An error is the one-based
        /// index of a pivot that is singular or not finite, also where only the
        /// rounding to the type of the factor made it so.
        pub fn $rf(up: Uplo, n: usize, a: &mut [$t], ld: usize, ipiv: &mut [isize]) -> Result<(), usize> {
            assert!(a.len() >= min_len(n,n,ld) && ipiv.len() >= n, "bismuth indefinite factor: short storage");
            let pos = |i,j| index(n,up,i) + index(n,up,j)*ld;
            let mut work = packed(n, |i,j| ($read)(&a[pos(i,j)], i == j));
            let status = factor(n, up, &mut work, &mut ipiv[..n]);
            for j in 0..n { for i in j..n { a[pos(i,j)] = ($write)(work[i+j*n]); } }
            let first = |p: &usize| index(n,up,*p-1);
            let rounded = unusable(n, up, &ipiv[..n], |i,j| ($read)(&a[pos(i,j)], i == j));
            status.err().into_iter().chain(rounded).min_by_key(first).map_or(Ok(()), Err)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Uplo::{Lower, Upper};

    /// The matrix with the given diagonal and `b` beside it, factored from both triangles, in all four types.
    fn all(d: &[f64], b: f64) -> [[Result<(), usize>; 4]; 2] {
        let n = d.len();
        [Lower, Upper].map(|up| {
            let a: Vec<f64> = (0..n * n).map(|q| if q % n == q / n { d[q / n] } else if (q % n).abs_diff(q / n) == 1 { b } else { 0.0 }).collect();
            let mut p = vec![0; n];
            let z: Vec<Z> = a.iter().map(|&v| [v, 0.0]).collect();
            [ssytrf(up, n, &mut a.iter().map(|&v| v as f32).collect::<Vec<_>>(), n, &mut p), dsytrf(up, n, &mut a.clone(), n, &mut p),
             chetrf(up, n, &mut z.iter().map(|z| z.map(|v| v as f32)).collect::<Vec<_>>(), n, &mut p), zhetrf(up, n, &mut z.clone(), n, &mut p)]
        })
    }

    #[test]
    fn pivots_that_are_not_finite_are_reported() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in 0..3 {
                let mut d = [4.0, 5.0, 6.0];
                d[at] = bad;
                assert_eq!(all(&d, 0.0), [[Err(at + 1); 4]; 2], "{bad} at {at}");
            }
            assert!(all(&[1.0, 2.0], bad).iter().flatten().all(|r| r.is_err()), "{bad} beside the diagonal");
        }
        assert_eq!(all(&[4.0, 5.0, 6.0], 1.0), [[Ok(()); 4]; 2]);
        assert_eq!(all(&[0.0, 0.0], 1e-30), [[Ok(()); 4]; 2]);
    }

    #[test]
    fn pivots_lost_in_single_precision_are_reported() {
        // The second pivot is about -1e-46 or -1e40, which are 0 and infinite as f32.
        for (a, b, d) in [(1.0, 1e-23, 0.0), (1e-10, 1e15, 3e38)] {
            for up in [Lower, Upper] {
                let (first, last) = if up == Lower { (a, d) } else { (d, a) };
                let m = [first, b, b, last];
                let mut p = [0; 2];
                let want = if up == Lower { Err(2) } else { Err(1) };
                let single = ssytrf(up, 2, &mut m.map(|v| v as f32), 2, &mut p);
                if b < 1.0 { assert_eq!((single, dsytrf(up, 2, &mut m.clone(), 2, &mut p)), (want, Ok(()))) }
                let complex = chetrf(up, 2, &mut m.map(|v| [v as f32, 0.0]), 2, &mut p);
                assert_eq!(single, complex);
                if single.is_ok() { // then every block that was stored can be divided by
                    let mut x = [1.0, 1.0];
                    ssysv(up, 2, 1, &mut m.map(|v| v as f32), 2, &mut p, &mut x, 2).unwrap();
                    assert!(x.iter().all(|v| v.is_finite()), "{x:?}");
                }
            }
        }
    }
}
