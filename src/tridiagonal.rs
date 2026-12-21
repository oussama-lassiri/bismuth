//! Pivoted LU factorization and solves for real and complex tridiagonal matrices.
//! Storage is compact: DL and DU contain the first sub- and superdiagonals, D
//! the diagonal, and DU2 receives the second superdiagonal created by pivoting.
use crate::CTranspose;

mod factor;
mod solve;

#[derive(Clone, Copy)]
pub(crate) struct Ops<T> {
    pub(crate) abs1: fn(T) -> f64,
    pub(crate) sub: fn(T, T) -> T,
    pub(crate) mul: fn(T, T) -> T,
    pub(crate) div: fn(T, T) -> T,
    pub(crate) conj: fn(T) -> T,
}

macro_rules! real {
    ($t:ty) => {{
        Ops { abs1: |x: $t| f64::from(x.abs()), sub: |a, b| a - b, mul: |a, b| a * b,
              div: |a, b| a / b, conj: |x| x }
    }};
}

macro_rules! complex {
    ($t:ty, $div:expr) => {{
        Ops {
            abs1: |[r, i]: [$t; 2]| f64::from(r.abs() + i.abs()),
            sub: |[ar, ai], [br, bi]| [ar - br, ai - bi],
            mul: |[ar, ai], [br, bi]| [ar * br - ai * bi, ar * bi + ai * br],
            div: $div, conj: |[r, i]| [r, -i],
        }
    }};
}

macro_rules! methods {
    ($trf:ident, $trs:ident, $sv:ident, $t:ty, $ops:expr) => {
        /// Computes tridiagonal LU with adjacent row pivoting. Pivots are zero-based.
        /// Returns the index of the first zero U diagonal after completing factorization.
        pub fn $trf(n: usize, dl: &mut [$t], d: &mut [$t], du: &mut [$t], du2: &mut [$t], ipiv: &mut [usize]) -> Result<(), usize> {
            factor::factor(n, dl, d, du, du2, ipiv, $ops)
        }

        /// Solves from the compact LU factors, in place in column-major B. Factors must be nonsingular.
        #[allow(clippy::too_many_arguments)]
        pub fn $trs(
            trans: CTranspose, n: usize, nrhs: usize, dl: &[$t], d: &[$t], du: &[$t], du2: &[$t], ipiv: &[usize],
            b: &mut [$t], ldb: usize,
        ) {
            solve::solve(trans, n, nrhs, dl, d, du, du2, ipiv, b, ldb, $ops)
        }

        /// Factors and solves a general tridiagonal system. DL's first n-2 entries
        /// receive U's second superdiagonal. B is unchanged on a singular system.
        pub fn $sv(n: usize, nrhs: usize, dl: &mut [$t], d: &mut [$t], du: &mut [$t], b: &mut [$t], ldb: usize) -> Result<(), usize> {
            solve::check_rhs(n, nrhs, b.len(), ldb);
            factor::check_diagonals(n, dl.len(), d.len(), du.len());
            let mut du2 = vec![<$t>::default(); n.saturating_sub(2)];
            let mut piv = vec![0; n];
            let result = $trf(n, dl, d, du, &mut du2, &mut piv);
            if result.is_ok() { $trs(CTranspose::NoTrans, n, nrhs, dl, d, du, &du2, &piv, b, ldb) }
            dl[..du2.len()].copy_from_slice(&du2);
            result
        }
    };
}

pub(crate) const S: Ops<f32> = real!(f32);
pub(crate) const D: Ops<f64> = real!(f64);
pub(crate) const C: Ops<[f32; 2]> = complex!(f32, |a: [f32; 2], b: [f32; 2]| {
    crate::zlu::div(a.map(f64::from), b.map(f64::from)).map(|v| v as f32)
});
pub(crate) const Z: Ops<[f64; 2]> = complex!(f64, crate::zlu::div);

methods!(sgttrf, sgttrs, sgtsv, f32, S);
methods!(dgttrf, dgttrs, dgtsv, f64, D);
methods!(cgttrf, cgttrs, cgtsv, [f32; 2], C);
methods!(zgttrf, zgttrs, zgtsv, [f64; 2], Z);
