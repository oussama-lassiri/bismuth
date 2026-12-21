//! LAPACK-style LU of general band matrices, without dense expansion.
//!
//! The input entry A(i,j) is at row `kl+ku+i-j` of band column j.
//! The first `kl` storage rows are reserved for pivot fill in U.
use crate::{tridiagonal::{C, D, S, Z}, CTranspose};

mod factor;
mod solve;

#[derive(Clone, Copy)]
pub(crate) struct Band {
    pub(crate) m: usize,
    pub(crate) n: usize,
    kl: usize,
    ku: usize,
    kv: usize,
    ld: usize,
}

impl Band {
    pub(crate) fn height(kl: usize, ku: usize) -> Option<usize> {
        kl.checked_mul(2)?.checked_add(ku)?.checked_add(1)
    }

    pub(crate) fn new(m: usize, n: usize, kl: usize, ku: usize, ld: usize) -> Option<Self> {
        (ld >= Self::height(kl, ku)?).then_some(Self { m, n, kl, ku, kv: kl + ku, ld })
    }

    pub(crate) fn rows(self, col: usize, factored: bool) -> std::ops::Range<usize> {
        let upper = if factored { self.kv } else { self.ku };
        col.saturating_sub(upper)..self.m.min(col.saturating_add(self.kl).saturating_add(1))
    }

    pub(crate) fn at(self, row: usize, col: usize) -> usize {
        let offset = if row >= col { self.kv + (row - col) } else { self.kv - (col - row) };
        col * self.ld + offset
    }

    fn check(&self, len: usize) {
        if self.m > 0 && self.n > 0 {
            let height = Self::height(self.kl, self.ku).unwrap();
            assert!(len >= height && (len - height) / self.ld >= self.n - 1, "band storage is too short");
        }
    }
}

macro_rules! methods {
    ($rf:ident, $rs:ident, $sv:ident, $t:ty, $ops:expr) => {
        /// Factors a compact general band matrix, returning the first zero U pivot index, if any.
        /// Pivots and the returned error index are zero-based.
        pub fn $rf(m: usize, n: usize, kl: usize, ku: usize, ab: &mut [$t], ldab: usize, piv: &mut [usize]) -> Result<(), usize> {
            let band = Band::new(m, n, kl, ku, ldab).expect("invalid band leading dimension");
            factor::factor(band, ab, piv, $ops)
        }

        /// Solves from compact band LU factors. The factor must be nonsingular.
        #[allow(clippy::too_many_arguments)]
        pub fn $rs(trans: CTranspose, n: usize, kl: usize, ku: usize, nrhs: usize, ab: &[$t], ldab: usize,
            piv: &[usize], b: &mut [$t], ldb: usize,
        ) {
            let band = Band::new(n, n, kl, ku, ldab).expect("invalid band leading dimension");
            solve::solve(trans, band, nrhs, ab, piv, b, ldb, $ops)
        }

        /// Factors and solves a band system. A singular factor is returned with B unchanged.
        #[allow(clippy::too_many_arguments)]
        pub fn $sv(n: usize, kl: usize, ku: usize, nrhs: usize, ab: &mut [$t], ldab: usize, piv: &mut [usize],
            b: &mut [$t], ldb: usize,
        ) -> Result<(), usize> {
            solve::check_rhs(n, nrhs, b.len(), ldb);
            $rf(n, n, kl, ku, ab, ldab, piv)?;
            $rs(CTranspose::NoTrans, n, kl, ku, nrhs, ab, ldab, piv, b, ldb);
            Ok(())
        }
    };
}

methods!(sgbtrf, sgbtrs, sgbsv, f32, S);
methods!(dgbtrf, dgbtrs, dgbsv, f64, D);
methods!(cgbtrf, cgbtrs, cgbsv, [f32; 2], C);
methods!(zgbtrf, zgbtrs, zgbsv, [f64; 2], Z);
