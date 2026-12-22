//! The loops behind the sparse matrix product, for any number of vectors side by side.
use super::Csr;
use core::ops::Range;

impl<S> Csr<S> {
    /// The given rows of the product with the values `val`, `P` numbers per entry (2 for complex), and `w` numbers per row
    /// of `x` and `y`. They are split into groups of 8, 4, 2 and 1 that stay in registers. Sums are f64 even if `T` is f32.
    pub(super) fn product<T: Copy + Into<f64>, F: Fn(f64) -> T + Copy, const P: usize>(
        &self, val: &[T], cast: F, rows: Range<usize>, w: usize, x: &[T], y: &mut [T],
    ) {
        assert!(val.len() == self.col.len() * P && (w == 0 || x.len() / w >= self.cols), "bismuth::sparse: x is too short");
        let (start, col) = (&self.start[rows.start..=rows.end], &self.col[..]);
        match w {
            1 => return group::<T, F, P, 1, true>(start, col, val, cast, w, 0, x, y),
            2 => return group::<T, F, P, 2, true>(start, col, val, cast, w, 0, x, y),
            4 => return group::<T, F, P, 4, true>(start, col, val, cast, w, 0, x, y),
            8 => return group::<T, F, P, 8, true>(start, col, val, cast, w, 0, x, y),
            _ => {}
        }
        let mut at = 0;
        while at < w {
            match w - at {
                1 => { group::<T, F, P, 1, false>(start, col, val, cast, w, at, x, y); at += 1 }
                2..=3 => { group::<T, F, P, 2, false>(start, col, val, cast, w, at, x, y); at += 2 }
                4..=7 => { group::<T, F, P, 4, false>(start, col, val, cast, w, at, x, y); at += 4 }
                _ => { group::<T, F, P, 8, false>(start, col, val, cast, w, at, x, y); at += 8 }
            }
        }
    }
}

wide! {
/// Numbers `at..at + G` of every row. `ALL` means that these are all of them, `G` = `w`.
fn group [T: Copy + Into<f64>, F: Fn(f64) -> T, const P: usize, const G: usize, const ALL: bool] [T, F, P, G, ALL]
    (start: &[usize], col: &[u32], val: &[T], cast: F, w: usize, at: usize, x: &[T], y: &mut [T]) {
    let (w, at) = if ALL { (G, 0) } else { (w, at) };
    let (val, near) = (val.as_chunks::<P>().0, x.as_chunks::<G>().0);
    for (s, y) in start.windows(2).zip(y.chunks_exact_mut(w)) {
        let (mut re, mut im) = ([0.0; G], [0.0; G]);
        for (&c, v) in col[s[0]..s[1]].iter().zip(&val[s[0]..s[1]]) {
            let x = if ALL { &near[c as usize] } else { x[c as usize * w + at..].first_chunk::<G>().unwrap() };
            for l in 0..G { re[l] += v[0].into() * x[l].into() }
            if P == 2 { for l in 0..G { im[l] += v[1].into() * x[l].into() } }
        }
        // For complex numbers `im` holds the products with the imaginary part, still in the order of `x`.
        if P == 2 { for l in (0..G - 1).step_by(2) { re[l] -= im[l + 1]; re[l + 1] += im[l] } }
        for l in 0..G { y[at + l] = cast(re[l]) }
    }
} }
