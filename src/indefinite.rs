//! Bunch–Kaufman diagonal pivoting for symmetric/Hermitian indefinite matrices.
//! Factors use LAPACK's triangle and signed, one-based IPIV convention.
mod factor;
mod solve;
pub(crate) use self::factor::factor;
pub(crate) use self::solve::solve;

use crate::Uplo;
pub(crate) type Cell = [f64; 2];
type Pair = [Cell; 2];

fn conj([r, i]: Cell) -> Cell { [r, -i] }
fn sub([ar, ai]: Cell, [br, bi]: Cell) -> Cell { [ar-br, ai-bi] }
fn mul([ar, ai]: Cell, [br, bi]: Cell) -> Cell { [ar*br-ai*bi, ar*bi+ai*br] }

fn scaled_block(a: f64, b: Cell, d: f64) -> (f64, f64, Cell, f64, f64) {
    let scale = a.abs().max(d.abs()).max(b[0].abs()).max(b[1].abs());
    let (a, d, b) = (a/scale, d/scale, b.map(|x| x/scale));
    let det = a*d - (b[0]*b[0] + b[1]*b[1]);
    (a, d, b, scale, det)
}

fn block(a: f64, b: Cell, d: f64, rhs: Pair, adjoint: bool) -> Pair {
    let (a, d, b, scale, det) = scaled_block(a,b,d);
    let rhs = rhs.map(|z| z.map(|x| x/scale));
    let b = if adjoint { conj(b) } else { b };
    [sub(rhs[0].map(|x| d*x), mul(rhs[1], b)).map(|x| x/det),
     sub(rhs[1].map(|x| a*x), mul(rhs[0], conj(b))).map(|x| x/det)]
}

/// Reversing both indices maps an upper factorization to the same lower-order
/// traversal without transposing the logical matrix or conjugating it twice.
pub(crate) fn index(n: usize, up: Uplo, i: usize) -> usize {
    if up == Uplo::Lower { i } else { n - 1 - i }
}

pub(crate) fn packed(n: usize, read: impl Fn(usize, usize) -> Cell) -> Vec<Cell> {
    let mut a = vec![[0.0; 2]; n*n];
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
            let mut work = vec![[0.0; 2]; n*rhs];
            for j in 0..rhs { for i in 0..n { work[i+j*n] = ($read)(&b[index(n,up,i)+j*ldb], false); } }
            solve(n, up, &factor, &ipiv[..n], &mut work)?;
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
typed!(ssytrf, ssytrs, ssysv, f32, |x: &f32,_| [f64::from(*x),0.0], |x: Cell| x[0] as f32);
typed!(dsytrf, dsytrs, dsysv, f64, |x: &f64,_| [*x,0.0], |x: Cell| x[0]);
typed!(chetrf, chetrs, chesv, [f32;2], |x: &[f32;2],d| [f64::from(x[0]),if d {0.0} else {f64::from(x[1])}], |x: Cell| x.map(|v| v as f32));
typed!(zhetrf, zhetrs, zhesv, [f64;2], |x: &[f64;2],d| [x[0],if d {0.0} else {x[1]}], |x: Cell| x);
