//! Aligns tilted views with the flat one to a few hundredths of a pixel, although the tilt itself shifts the tissue.
//!
//! Slanted light moves sideways on its way through the section, so fibres at the bottom and at the top lie at different
//! places in every tilted view (see [`slant`](super::slant)). Methods that look for the best match take a part of this for
//! a movement of the camera. Here the two are told apart: half the difference of two opposite views holds the difference
//! of their movements and the change `dM/dx`, for the other pair `dM/dy`, of one unknown image `M`. The changes of an
//! image add up to nothing on every closed way. A movement does not, so it is found from the sums around many blocks,
//! whatever `M` is. The mean of two opposite views is free of `M` and gives the sum of their movements.
//!
//! One movement is itself the change of an image: all four views moving outwards or inwards by the same way, as when the
//! focus is off. It is taken from the images as if there were no `M`, which leaves up to a few tenths of a pixel of it.
//! The same holds if this way changes slowly over the image. [`slant::upright`](super::slant::upright) removes the rest.
use super::maps::{transform, Between};
use super::each;

/// An affine map from (row, column, 1) of the result to the (row, column) it comes from, as [`transform`] takes it.
pub type Map = [[f64; 3]; 2];
pub const STAY: Map = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
/// Pixels taken together, and rounds at this size.
const PLAN: [(usize, usize); 3] = [(8, 3), (4, 3), (2, 4)];
/// Size of the blocks, and from one to the next.
const BLOCK: usize = 16;
const NEXT: usize = 4;
/// Unknowns. Every movement has three: a constant, and what grows along the rows and along the columns. From the sums
/// around blocks: rows in the first pair, columns in the second, how the pairs differ in the way outwards, and light. From
/// the means: rows, columns and light, and two for the blur by the depth.
const ODD: usize = 12;
const EVEN: usize = 11;

/// Finds the maps of five views: flat, and tilted by one angle towards 0, 90, 180 and 270 degrees. `views` are the means
/// over the filter angles, one image after the other, with at least 128 rows and `columns`. `start`: maps to begin with;
/// they may be about ten pixels off. `down` as for [`slant::upright`](super::slant::upright).
pub fn align(views: &[f32], columns: usize, start: [Map; 5], down: bool) -> [Map; 5] {
    let rows = views.len() / 5 / columns.max(1);
    assert!(rows >= 128 && columns >= 128 && views.len() == 5 * rows * columns, "bismuth::pli: five views of at least 128 by 128 pixels needed");
    let mut maps = start;
    maps[0] = STAY;
    for (size, rounds) in PLAN {
        let (n, k) = (rows / size, columns / size);
        if n.min(k) < 3 * BLOCK { continue }
        let views: Vec<Vec<f32>> = views.chunks(rows * columns).map(|v| shrink(v, columns, size, n, k)).collect();
        let flat = bright(&views[0], k);
        let mut slopes = vec![[0.0f32; 2]; n * k];
        each(slopes.chunks_mut(k).enumerate(), |(r, out)| for (c, o) in out.iter_mut().enumerate() { *o = slope(&flat, n, k, r, c) });
        for _ in 0..rounds {
            let mut moved = vec![0.0; n * k];
            let logs: Vec<Vec<f32>> = (1..5).map(|q| { transform(&views[q], n, k, resized(maps[q], 1.0 / size as f64), Between::Cubic, &mut moved); bright(&moved, k) }).collect();
            let found = movements(&flat, &slopes, &logs, n, k, if down { -1.0 } else { 1.0 });
            for (map, m) in maps[1..].iter_mut().zip(found) {
                // The movement in pixels at (y, x) from the middle, in units of the size, is m[0] + m[1] y + m[2] x.
                let (n, k) = (n as f64, k as f64);
                let step = [0, 3].map(|i: usize| [-m[i + 1] / n, -m[i + 2] / k, -m[i] + (m[i + 1] + m[i + 2]) / 2.0]);
                let step = [[1.0 + step[0][0], step[0][1], step[0][2]], [step[1][0], 1.0 + step[1][1], step[1][2]]];
                let now = resized(*map, 1.0 / size as f64);
                *map = resized(now.map(|a| [0, 1, 2].map(|j: usize| a[0] * step[0][j] + a[1] * step[1][j] + if j == 2 { a[2] } else { 0.0 })), size as f64);
            }
        }
    }
    maps
}
/// The same map between images whose pixels are `by` times smaller. Pixel centres lie half a pixel inside.
fn resized(m: Map, by: f64) -> Map {
    let half = (by - 1.0) / 2.0;
    m.map(|[a, b, c]| [a, b, c * by + half - (a + b) * half])
}
/// Means over blocks of `size` by `size` pixels.
fn shrink(v: &[f32], columns: usize, size: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    each(out.chunks_mut(k).enumerate(), |(r, out)| for (c, o) in out.iter_mut().enumerate() {
        let sum: f64 = (0..size).map(|y| v[(r * size + y) * columns + c * size..][..size].iter().map(|&v| f64::from(v)).sum::<f64>()).sum();
        *o = (sum / (size * size) as f64) as f32;
    });
    out
}
/// Logarithm of an image, smoothed with a Gaussian of one pixel. NaN near pixels without light or outside the view.
fn bright(v: &[f32], k: usize) -> Vec<f32> {
    let bell = [0, 1, 2, 3, 4].map(|i| (-0.5 * f64::from(i * i)).exp() as f32);
    let n = v.len() / k;
    // Beyond the border the last pixel repeats.
    let at = |i: usize, j: usize, end: usize| (i + j).saturating_sub(4).min(end - 1);
    let weight = 1.0 / (bell[0] + 2.0 * (bell[1] + bell[2] + bell[3] + bell[4]));
    let mut across = vec![0.0f32; v.len()];
    each(across.chunks_mut(k).zip(v.chunks(k)), |(out, row)| for (c, o) in out.iter_mut().enumerate() { *o = (0..9usize).map(|j| bell[j.abs_diff(4)] * row[at(c, j, k)]).sum::<f32>() * weight });
    let mut out = vec![0.0f32; v.len()];
    each(out.chunks_mut(k).enumerate(), |(r, out)| {
        for j in 0..9usize { for (o, v) in out.iter_mut().zip(&across[at(r, j, n) * k..][..k]) { *o += bell[j.abs_diff(4)] * weight * v } }
        for o in out { *o = if *o > 0.0 { o.ln() } else { f32::NAN } }
    });
    out
}
/// Change of an image from row to row and along the row.
fn slope(v: &[f32], n: usize, k: usize, r: usize, c: usize) -> [f32; 2] {
    let (up, down, left, right) = (r.saturating_sub(1), (r + 1).min(n - 1), c.saturating_sub(1), (c + 1).min(k - 1));
    [(v[down * k + c] - v[up * k + c]) / (down - up) as f32, (v[r * k + right] - v[r * k + left]) / (right - left) as f32]
}

/// Movements of the four tilted views: for rows and columns each a constant and the parts that grow along the rows and
/// the columns, from -1/2 to 1/2 over the image.
fn movements(flat: &[f32], slopes: &[[f32; 2]], logs: &[Vec<f32>], n: usize, k: usize, sign: f64) -> [[f64; 6]; 4] {
    let place = |r: usize, c: usize| [1.0, r as f64 / n as f64 - 0.5, c as f64 / k as f64 - 0.5];
    // What a movement does to a pixel, for every unknown of one pair.
    let shift = |at: usize| { let (p, [y, x]) = (place(at / k, at % k), slopes[at].map(f64::from)); [y * p[0], y * p[1], y * p[2], x * p[0], x * p[1], x * p[2]] };
    let half = |pair: usize, at: usize, sign: f64| (f64::from(logs[pair][at]) + sign * f64::from(logs[pair + 2][at])) / 2.0;
    // The mean of a pair, less the flat view: movement, blur by the depth in both directions, light.
    let mut even = vec![Sums::<EVEN, 2>::new(); (n - 8) / 2];
    each(even.iter_mut().enumerate(), |(i, s)| for c in (4..k - 4).step_by(2) {
        let (r, at) = (4 + 2 * i, (4 + 2 * i) * k + c);
        let (m, p) = (shift(at), place(r, c));
        let bend = [f64::from(slopes[at + k][0] - slopes[at - k][0]) / 2.0, f64::from(slopes[at + 1][1] - slopes[at - 1][1]) / 2.0];
        s.add([m[0], m[1], m[2], m[3], m[4], m[5], bend[0], bend[1], p[0], p[1], p[2]], [0, 1].map(|q| half(q, at, 1.0) - f64::from(flat[at])));
    });
    let mean = Sums::solve(&even, 1e-9);
    // Sums around blocks: along the columns' direction the first pair, along the rows' direction the second.
    let mut odd = vec![Sums::<ODD, 1>::new(); (n - BLOCK - 8) / NEXT];
    each(odd.iter_mut().enumerate(), |(i, s)| for left in (4..k - BLOCK - 4).step_by(NEXT) {
        let top = 4 + i * NEXT;
        let (mut row, mut value) = ([0.0; ODD], 0.0);
        let mut edge = |pair: usize, at: usize, w: f64| {
            let m = shift(at);
            for j in 0..3 {
                row[3 * pair + j] += w * m[3 * pair + j];
                row[6 + j] += w * if pair == 0 { m[3 + j] } else { -m[j] };
            }
            value += w * if pair == 0 { half(0, at, -1.0) } else { sign * half(1, at, -1.0) };
        };
        for j in 0..BLOCK {
            for (r, w) in [(top - 1, -0.5), (top, -0.5), (top + BLOCK - 1, 0.5), (top + BLOCK, 0.5)] { edge(0, r * k + left + j, w) }
            for (c, w) in [(left - 1, 0.5), (left, 0.5), (left + BLOCK - 1, -0.5), (left + BLOCK, -0.5)] { edge(1, (top + j) * k + c, w) }
        }
        for (o, p) in row[9..].iter_mut().zip(place(top + BLOCK / 2, left + BLOCK / 2)) { *o = 0.01 * BLOCK as f64 * p }
        s.add(row, [value]);
    });
    let [t] = Sums::solve(&odd, 1e-5);
    let mut turn = [[t[0], t[1], t[2], t[6], t[7], t[8]], [-t[6], -t[7], -t[8], t[3], t[4], t[5]]];
    // The way outwards, from what these leave of both images.
    let mut out = vec![Sums::<3, 1>::new(); (n - 8) / 2];
    each(out.iter_mut().enumerate(), |(i, s)| for c in (4..k - 4).step_by(2) {
        let at = (4 + 2 * i) * k + c;
        let m = shift(at);
        for (q, sign) in [(0, 1.0), (1, sign)] {
            let rest = sign * half(q, at, -1.0) - m.iter().zip(&turn[q]).map(|(a, b)| a * b).sum::<f64>();
            s.add([0, 1, 2].map(|j| m[j + 3 - 3 * q]), [rest]);
        }
    });
    let [far] = Sums::solve(&out, 1e-9);
    for j in 0..3 { turn[0][3 + j] += far[j]; turn[1][j] += far[j] }
    for t in &mut turn[1] { *t *= sign }
    [(0, 1.0), (1, 1.0), (0, -1.0), (1, -1.0)].map(|(q, side)| [0, 1, 2, 3, 4, 5].map(|i: usize| mean[q][i] + side * turn[q][i]))
}

/// Normal equations of a least squares fit with `N` unknowns for `K` images at once.
#[derive(Clone)]
struct Sums<const N: usize, const K: usize> { a: [[f64; N]; N], b: [[f64; N]; K] }
impl<const N: usize, const K: usize> Sums<N, K> {
    fn new() -> Self { Self { a: [[0.0; N]; N], b: [[0.0; N]; K] } }
    fn add(&mut self, row: [f64; N], values: [f64; K]) {
        if !(row.iter().sum::<f64>() + values.iter().sum::<f64>()).is_finite() { return }
        for i in 0..N {
            for j in 0..=i { self.a[i][j] += row[i] * row[j] }
            for (b, v) in self.b.iter_mut().zip(values) { b[i] += row[i] * v }
        }
    }
    /// The unknowns, each held towards 0 with `hold` times the mean weight. By Cholesky's method.
    fn solve(parts: &[Self], hold: f64) -> [[f64; N]; K] {
        let mut all = Self::new();
        for p in parts {
            for i in 0..N { for j in 0..=i { all.a[i][j] += p.a[i][j] } }
            for (b, p) in all.b.iter_mut().zip(&p.b) { for i in 0..N { b[i] += p[i] } }
        }
        let floor = hold * (0..N).map(|i| all.a[i][i]).sum::<f64>() / N as f64;
        if !(floor > 0.0) { return [[0.0; N]; K] }
        let mut l = all.a;
        for i in 0..N { for j in 0..=i {
            let v = l[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j { (v + floor).sqrt() } else { v / l[j][j] };
        } }
        all.b.map(|mut b| {
            for i in 0..N { b[i] = (b[i] - (0..i).map(|k| l[i][k] * b[k]).sum::<f64>()) / l[i][i] }
            for i in (0..N).rev() { b[i] = (b[i] - (i + 1..N).map(|k| l[k][i] * b[k]).sum::<f64>()) / l[i][i] }
            b
        })
    }
}
