//! Keep an update together with its effect on the equation. For four inputs
//! the coefficient is a complex 4x4 matrix, not four unrelated scalars.
use super::vector::{axpy, gram, Mat};
use super::*;

pub(super) struct Direction {
    pub z: Field,
    pub image: Field,
    transform: Mat,
}

impl Direction {
    pub fn new(n: usize) -> Self {
        Self {
            z: vec![ZERO; n],
            image: vec![ZERO; n],
            transform: Mat::zero(),
        }
    }

    pub fn factor(&mut self, shared: bool) -> usize {
        let (t, rank) = gram(&self.image, &self.image, shared).whitening(shared);
        self.transform = t;
        rank
    }

    // Subtract the projection from r, adding its preimage to the
    // answer (or subtracting it when orthogonalizing a new direction).
    pub fn project(
        &self,
        r: &mut Field,
        x: &mut Field,
        shared: bool,
        subtract: bool,
        screen: bool,
    ) -> bool {
        let rhs = gram(&self.image, r, shared);
        let coeff = self.transform.least_squares(&rhs);
        if screen && !coeff.useful(&rhs) {
            return false;
        }
        axpy(r, &self.image, coeff, -1., shared);
        axpy(x, &self.z, coeff, if subtract { -1. } else { 1. }, shared);
        true
    }

    // Preserve normalized responses, not copies of unscaled user inputs.
    // The operator stays borrowed for the lifetime of the workspace.
    pub fn learn(
        &mut self,
        ids: &[usize],
        b: &[Vec<Spinor>],
        x: &[Vec<Spinor>],
        scales: &[f64],
        norms: &[f64],
    ) -> bool {
        let chunks = self.z.chunks_mut(128).zip(self.image.chunks_mut(128));
        parallel(chunks.enumerate(), |(part, (xs, bs))| {
            for ((z, y), &id) in xs.iter_mut().zip(bs).zip(&ids[part * 128..]) {
                *z = ZERO;
                *y = ZERO;
                for l in 0..b.len() {
                    if norms[l] == 0. {
                        continue;
                    }
                    for (dst, src) in [(z.iter_mut(), &x[l][id]), (y.iter_mut(), &b[l][id])] {
                        for (row, &a) in dst.zip(src.iter().flatten().flatten()) {
                            row[l] = ((a / scales[l]) / norms[l]) as f32;
                        }
                    }
                }
            }
        });
        self.z.iter().flatten().flatten().all(|x| x.is_finite()) && self.factor(true) > 0
    }
}
