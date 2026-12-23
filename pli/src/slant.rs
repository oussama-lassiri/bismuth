//! Takes the sideways way of slanted light out of tilted measurements.
//!
//! Light that is tilted by 3.9 degrees moves sideways by 4 µm on its way through 60 µm of tissue, two pixels of the
//! LMP-3D. Fibres at the bottom and at the top of a section therefore shift against each other from view to view. A fit
//! that takes the views as images of the same tissue reads this shift as inclination wherever the tissue changes from
//! pixel to pixel.
//!
//! Views from opposite sides tell the two apart. Let `D` be the delay of a view times `exp(2 i direction)`, in units of
//! a quarter wave, `w` the part of `sqrt(thickness) * axis` in the plane as a complex number and `Z` the part out of
//! it. Seen from above, `D = w²`. Half the difference of the views tilted towards 0 and 180 degrees is, to first order,
//! `A = 2 t Z w + dm/dx`, and that of 90 and 270 degrees `B = 2 i t Z w + dm/dy`. Here `t` is the tilt, and `m` the
//! first moment of the signal over the depth, times `t`. The inclination cancels in `A + i B = dm/dx + i dm/dy`: this
//! sum shows the shift alone. It gives the changes of `m` without knowing how far the light moves, how thick the
//! section is or how strongly it refracts. Subtracting them from the views leaves the inclination.
//!
//! That holds for smooth, small shifts of layers that turn the light little. Which way the light moves only changes the
//! sign of `m`.
//!
//! The first round takes `m` from `A + i B`. The next ones subtract the inclination from `A` and `B` and use both. For
//! that they need `Z`, which follows from what the last `m` leaves of `A` and `B`, because the mean of all views shows
//! `w²`. The neighbours help with both as in [`super::shared`]: steep fibres show so little of `w` that a pixel alone
//! would not do. Every round solves for `m` by least squares, with a prior that its changes are about as large as those
//! seen nearby. That keeps noise out of calm tissue.
use super::math::{asin, sin_cos};
use super::shared::{learn, roots, UNKNOWN};
use super::tilt::{prepare, Setup};
use super::{collect, each, excerpt, lane, load, Lane, Lines, CHUNK, L};
use core::f64::consts::{FRAC_PI_2, PI};

/// Steps of the solver in every round. What the estimate of `Z` misses looks like a shift that is the same everywhere. The
/// solver finds such wide shifts last, so the rounds that depend on `Z` stop early: with more steps steep fibres get worse.
const STEPS: [usize; 3] = [60, 20, 20];
/// Width of the Gaussian that says what is nearby, in pixels.
const NEARBY: f64 = 2.0;
/// The smallest changes that the prior expects: their square as a multiple of the noise.
const LEAST: f32 = 3.0;
/// Rows per task of the solver. Each task computes eight more for its neighbours.
const BAND: usize = 32;

type Pair = [f32; 2]; // a complex number
/// `A` and `B` of a pixel, and the variances of their noise: 0 where no light was measured or a view is almost saturated.
/// `B` belongs to the direction in which the rows follow each other.
#[derive(Clone, Copy, Default)]
struct Seen { a: Pair, b: Pair, noise: [f32; 2] }
/// Delays above this are too uncertain: 1.3 of the 1.57 radians of a quarter wave.
const MOST: f64 = 1.3;

/// The images without the sideways way of the light, in the order of `images`, for [`super::shared::fit_shared`] or
/// [`super::tilt::fit`]. The flat view stays as it is. Neighbouring pixels share a part of their noise afterwards.
///
/// `setup` must be a flat view and four tilted by one angle towards 0, 90, 180 and 270 degrees, as [`Setup::five`] makes
/// them. `images` must show a single section with rows of `columns` pixels that run towards 0 degrees. The rows follow each
/// other towards 90 degrees, or towards 270 with `down`, as on a screen where angles count counterclockwise. The wrong
/// choice does harm. Neighbours up to `radius` pixels away help to find the inclination between the rounds, with 0 none.
pub fn upright<T: Copy + Into<f64> + Sync>(setup: &Setup, images: &[T], columns: usize, down: bool, radius: usize) -> Vec<f32> {
    let mut out = vec![0.0; images.len()];
    upright_into(setup, images, columns, down, radius, &mut out);
    out
}
/// [`upright`] with a place for the result.
pub(super) fn upright_into<T: Copy + Into<f64> + Sync>(setup: &Setup, images: &[T], columns: usize, down: bool, radius: usize, out: &mut [f32]) {
    let five = Setup::five(setup.tilts.last().map_or(0.0, |t| t.0), setup.angles, setup.gain);
    let same = setup.tilts.iter().zip(&five.tilts).all(|(a, b)| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
    assert!(setup.tilts.len() == 5 && same && setup.tilts[1].0 > 0.0, "bismuth::pli: a flat view and four tilted by one angle towards 0, 90, 180 and 270 degrees needed");
    let (_, waves, pixels) = prepare(setup, images);
    assert!(columns > 0 && pixels % columns == 0, "bismuth::pli: the images must consist of full rows");
    assert!(radius <= 50, "bismuth::pli: a radius of up to 50 needed");
    let sign = if down { -1.0 } else { 1.0 };
    // Besides the differences of the views, the delay `w²` and its variance.
    let (mut seen, mut flat) = (collect(pixels, |_| Seen::default()), Lines::new(3, columns, pixels));
    each(seen.chunks_mut(columns).zip(flat.rows()).enumerate(), |(row, (seen, square))| {
        square[2 * columns..].fill(UNKNOWN);
        let mut part = Vec::new();
        let apart = excerpt(images, pixels, row * columns, columns, &mut part);
        for (g, seen) in seen.chunks_mut(L).enumerate() {
            let all = [0, 1, 2, 3, 4].map(|q| view(&part, apart, q, g * L, seen.len(), &waves));
            for (l, s) in seen.iter_mut().enumerate() {
                let [flat, views @ ..] = all.map(|(mean, d)| (mean[l], d.map(|d| d[l])));
                if [flat].iter().chain(&views).all(|v| v.0 > 0.0 && v.0 < f64::INFINITY && v.1[0].hypot(v.1[1]) < MOST) {
                    let half = |q: usize, sign: f64| [0, 1].map(|k: usize| (sign * (views[q].1[k] - views[q + 2].1[k]) / 2.0) as f32);
                    let noise = |(mean, d): (f64, [f64; 2])| setup.gain / (setup.angles as f64 * mean * d[0].hypot(d[1]).cos().powi(2));
                    *s = Seen { a: half(0, 1.0), b: half(1, sign), noise: [0, 1].map(|q| (noise(views[q]) + noise(views[q + 2])) as f32) };
                    // The flat view shows it, and so does the mean of the others, where the tilts cancel. The surer one counts more.
                    let (one, four) = (noise(flat), views.map(noise).iter().sum::<f64>() / 16.0);
                    for k in 0..2 { square[k * columns + g * L + l] = ((four * flat.1[k] + one * views.iter().map(|v| v.1[k]).sum::<f64>() / 4.0) / (one + four) / FRAC_PI_2) as f32 }
                    square[2 * columns + g * L + l] = (2.0 * one * four / (one + four) / FRAC_PI_2.powi(2)) as f32;
                }
            }
        }
    });
    let plane = roots(&if radius == 0 { flat } else { learn::<2>(&flat, &flat, 1.0, radius) });
    let mut moment = Lines::new(2, columns, pixels);
    improve(&seen, columns, STEPS[0], true, sign as f32, &mut moment);
    for steps in &STEPS[1..] {
        let rest = without_slope(setup.tilts[1].0, sign, &seen, &plane, &moment, radius);
        improve(&rest, columns, *steps, false, sign as f32, &mut moment);
    }
    let (flat, tilted) = out.split_at_mut(setup.angles * pixels);
    each(flat.chunks_mut(CHUNK).zip(images.chunks(CHUNK)), |(out, images)| for (o, &i) in out.iter_mut().zip(images) { *o = i.into() as f32 });
    without_shift(images, &waves, &seen, &moment, sign, tilted);
}

wide! {
/// Means of eight pixels in a view and their delays, cut where they are almost a quarter wave.
fn view [T: Copy + Into<f64>] [T] (images: &[T], pixels: usize, tilt: usize, first: usize, count: usize, waves: &[[f64; 2]]) -> (Lane, [Lane; 2]) {
    let (mut sum, mut u) = ([0.0; L], [[0.0; L]; 2]);
    for (i, w) in waves.iter().enumerate() {
        let at = &images[(tilt * waves.len() + i) * pixels + first..][..count];
        let v: Lane = match at.first_chunk::<L>() { Some(at) => at.map(|v| v.into()), None => lane(|l| at.get(l).map_or(1.0, |&v| v.into())) };
        for l in 0..L { sum[l] += v[l]; u[0][l] += w[0] * v[l]; u[1][l] += w[1] * v[l] }
    }
    let u = u.map(|u| lane(|l| 2.0 * u[l] / sum[l]));
    let r = lane(|l| (u[0][l] * u[0][l] + u[1][l] * u[1][l]).sqrt());
    let delay = asin(&r.map(|r| if r < 0.98 { r } else { 0.98 }));
    let longer = lane(|l| if r[l] > 1e-6 { delay[l] / r[l] } else { 1.0 });
    (sum.map(|sum| sum / waves.len() as f64), u.map(|u| lane(|l| u[l] * longer[l])))
} }
/// The signals of eight delays.
#[inline(always)]
fn signal(d: &[Lane; 2]) -> [Lane; 2] {
    let r = lane(|l| (d[0][l] * d[0][l] + d[1][l] * d[1][l]).sqrt());
    let (s, _) = sin_cos(&r.map(|r| if r < FRAC_PI_2 { r } else { FRAC_PI_2 }));
    let shorter = lane(|l| if r[l] > 1e-6 { s[l] / r[l] } else { 1.0 });
    d.map(|d| lane(|l| d[l] * shorter[l]))
}

/// What the inclination of the fibres leaves of `A` and `B`.
fn without_slope(tilt: f64, sign: f64, seen: &[Seen], plane: &Lines, moment: &Lines, radius: usize) -> Vec<Seen> {
    let (columns, sign, p, q) = (moment.columns, sign as f32, (PI * tilt.sin()) as f32, (PI * tilt.tan()) as f32);
    // `A` and `B` of a fibre with the same part in the plane and 1 out of it.
    let whole = |row: usize, c: usize| { let [x, y] = [0, 1].map(|k: usize| plane.line(row, k)[c]); [[p * x, q * y], [-sign * p * y, sign * q * x]] };
    let steep = Lines::new(2, columns, seen.len()).fill(|row, out| {
        let mut by = vec![0.0; 4 * columns];
        changes(moment, row, &mut by);
        for c in 0..columns {
            let (s, whole) = (&seen[row * columns + c], whole(row, c));
            (out[c], out[columns + c]) = if s.noise[0] == 0.0 { (0.0, UNKNOWN) } else {
                // Least squares, with a prior that the part out of the plane is about 1 at most.
                let (mut sum, mut firm) = (0.0, 1.0);
                for (d, seen) in [s.a, s.b].iter().enumerate() { for k in 0..2 {
                    let v = 2.0 * whole[d][k] / s.noise[d];
                    (sum, firm) = (sum + v * (seen[k] - by[(2 * d + k) * columns + c]), firm + v * whole[d][k]);
                } }
                (sum / firm, 1.0 / firm)
            };
        }
    });
    let steep = if radius == 0 { steep } else { learn::<1>(plane, &steep, 1.0, radius) };
    collect(seen.len(), |i| {
        let (mut s, [a, b], z) = (seen[i], whole(i / columns, i % columns), steep.line(i / columns, 0)[i % columns]);
        if s.noise[0] > 0.0 { for k in 0..2 { (s.a[k], s.b[k]) = (s.a[k] - z * a[k], s.b[k] - z * b[k]) } }
        s
    })
}

/// The tilted images after the changes of `moment` were taken from their delays.
fn without_shift<T: Copy + Into<f64> + Sync>(images: &[T], waves: &[[f64; 2]], seen: &[Seen], moment: &Lines, sign: f64, out: &mut [f32]) {
    let (n, pixels, columns) = (waves.len(), seen.len(), moment.columns);
    // The parts of all tilted images that belong to one row.
    let mut rows: Vec<Vec<&mut [f32]>> = (0..pixels / columns).map(|_| Vec::with_capacity(4 * n)).collect();
    for image in out.chunks_mut(pixels.max(1)) { for (row, part) in rows.iter_mut().zip(image.chunks_mut(columns)) { row.push(part) } }
    each(rows.iter_mut().enumerate(), |(row, parts)| {
        let (seen, mut part, mut by) = (&seen[row * columns..][..columns], Vec::new(), vec![0.0; 4 * columns]);
        let apart = excerpt(images, pixels, row * columns, columns, &mut part);
        changes(moment, row, &mut by);
        // What the two waves of every tilted view gain.
        let mut gains = vec![0.0; 8 * columns];
        for from in (0..columns).step_by(L) { for (q, sign) in [-1.0, -sign, 1.0, sign].into_iter().enumerate() { gain(&part, apart, q, from, waves, &by, sign, &mut gains) } }
        for (i, out) in parts.iter_mut().enumerate() {
            let (q, w) = (i / n, waves[i % n]);
            add_waves(&part[(n + i) * apart..][..columns], w, &gains[2 * q * columns..][..2 * columns], seen, out);
        }
    });
}
wide! {
/// Writes what eight pixels of the tilted view `q` gain in both waves if `by` changes their delays.
fn gain [T: Copy + Into<f64>] [T] (images: &[T], pixels: usize, q: usize, from: usize, waves: &[[f64; 2]], by: &[f32], sign: f64, gains: &mut [f64]) {
    let columns = by.len() / 4;
    let (mean, delay) = view(images, pixels, q + 1, from, L.min(columns - from), waves);
    let by = [0, 1].map(|k: usize| load(&by[(q % 2 * 2 + k) * columns + from..][..L.min(columns - from)]));
    let (old, new) = (signal(&delay), signal(&[0, 1].map(|k: usize| lane(|l| delay[k][l] + sign * by[k][l]))));
    for k in 0..2 { for (l, g) in gains[(2 * q + k) * columns..][from..columns].iter_mut().take(L).enumerate() { *g = mean[l] * (new[k][l] - old[k][l]) } }
} }
wide! {
/// A row of an image with these gains. Pixels that say nothing stay as they are.
fn add_waves [T: Copy + Into<f64>] [T] (image: &[T], w: [f64; 2], gains: &[f64], seen: &[Seen], out: &mut [f32]) {
    let (a, b) = gains.split_at(image.len());
    for ((((o, &i), a), b), s) in out.iter_mut().zip(image).zip(a).zip(b).zip(seen) {
        let v: f64 = i.into();
        *o = if s.noise[0] == 0.0 { v } else { (v + w[0] * a + w[1] * b).max(0.0) } as f32;
    }
} }

/// Weights of the differences between the pixels 1, 2, 3 and 4 steps to both sides that make up a slope. The last ones are
/// exact for wide structures and within 5% for waves down to 2.7 pixels, where half the difference of the next pixels falls
/// short by 70%. Towards the border there is less and less room. The first one is for the last pixel, which can only be
/// compared with the pixel before it.
const SLOPE: [[f32; 4]; 5] = [[1.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [2.0 / 3.0, -1.0 / 12.0, 0.0, 0.0], [0.75, -0.15, 1.0 / 60.0, 0.0], [0.93338, -0.37513, 0.16433, -0.04403]];
#[inline(always)]
fn slope(i: usize, last: usize) -> &'static [f32; 4] { &SLOPE[i.min(last - i).min(4)] }

/// What to compute in one direction from numbers `v`: their slopes, the transpose of that, or the transpose with the
/// squares of all weights.
const SLOPES: usize = 0;
const TRANSPOSE: usize = 1;
const SQUARES: usize = 2;
/// That for the number `i` of a line that ends with number `last`.
#[inline(always)]
fn one<const M: usize>(i: usize, last: usize, v: impl Fn(usize) -> f32) -> f32 {
    let mut sum = 0.0;
    if M == SLOPES {
        let room = i.min(last - i).max(1);
        for (j, w) in slope(i, last).iter().enumerate() { let far = (j + 1).min(room); sum += w * (v(i + far.min(last - i)) - v(i - far.min(i))) }
        return sum;
    }
    let change = |w: f32| if M == SQUARES { w * w } else { w };
    for j in 1..=4 {
        if i >= j { sum += change(slope(i - j, last)[j - 1]) * v(i - j) }
        if i + j <= last { sum += change(-slope(i + j, last)[j - 1]) * v(i + j) }
    }
    sum + change(f32::from(i == last) - f32::from(i == 0)) * v(i)
}
wide! {
/// Adds the same to `out` for a line of numbers far from the border. `after` and `before` hold the numbers 1 to 4 steps away.
fn middle [const M: usize] [M] (out: &mut [f32], after: [&[f32]; 4], before: [&[f32]; 4]) {
    let n = out.len();
    let ([a, b, c, d], [e, f, g, h], w) = (after.map(|v| &v[..n]), before.map(|v| &v[..n]), &SLOPE[4]);
    let pair = |j: usize, after: f32, before: f32| match M { SLOPES => w[j] * (after - before), TRANSPOSE => w[j] * (before - after), _ => w[j] * w[j] * (before + after) };
    for i in 0..n { out[i] += pair(0, a[i], e[i]) + pair(1, b[i], f[i]) + pair(2, c[i], g[i]) + pair(3, d[i], h[i]) }
} }
/// So many numbers at both ends need [`one`].
const fn edge(m: usize) -> usize { if m == SLOPES { 4 } else { 8 } }
/// Adds the same to `out` in the direction of a row.
fn along<const M: usize>(of: &[f32], out: &mut [f32]) {
    let (n, edge) = (out.len(), edge(M));
    let end = n.saturating_sub(edge).max(edge);
    for i in (0..edge.min(n)).chain(end..n) { out[i] += one::<M>(i, n - 1, |i| of[i]) }
    if end > edge { middle::<M>(&mut out[edge..end], [1, 2, 3, 4].map(|j| &of[edge + j..]), [1, 2, 3, 4].map(|j| &of[edge - j..])) }
}
/// Adds the same to `out` from row to row, for all numbers of row `i`.
fn across<'a, const M: usize>(i: usize, last: usize, of: impl Fn(usize) -> &'a [f32], out: &mut [f32]) {
    if i >= edge(M) && i + edge(M) <= last { middle::<M>(out, [1, 2, 3, 4].map(|j| of(i + j)), [1, 2, 3, 4].map(|j| of(i - j))) }
    else { for (c, out) in out.iter_mut().enumerate() { *out += one::<M>(i, last, |i| of(i)[c]) } }
}

/// Changes of `m` along a row and from row to row: a line each for the real and the imaginary parts of both.
fn changes(m: &Lines, row: usize, out: &mut [f32]) {
    let last = m.of.len() / m.lines / m.columns - 1;
    out.fill(0.0);
    let (x, y) = out.split_at_mut(2 * m.columns);
    for (k, x) in x.chunks_mut(m.columns).enumerate() { along::<SLOPES>(m.line(row, k), x) }
    for (k, y) in y.chunks_mut(m.columns).enumerate() { across::<SLOPES>(row, last, |i| m.line(i, k), y) }
}
/// The transpose of [`changes`] for what `flow` writes into its four lines for a row. `done` gets every row of the result.
/// Its numbers end up in `sums`.
fn back(flow: impl Fn(usize, &mut [f32]) + Sync, out: &mut Lines, sums: &mut [f64], done: impl Fn(usize, &[f32]) -> f64 + Sync) {
    let (columns, rows) = (out.columns, sums.len());
    each(out.of.chunks_mut(BAND * 2 * columns).zip(sums.chunks_mut(BAND)).enumerate(), |(band, (out, sums))| {
        // The nine rows around the one that is computed. They stay in the cache.
        let mut held = vec![0.0; 9 * 4 * columns];
        let mut next = (band * BAND).saturating_sub(4);
        for (row, (out, sum)) in (band * BAND..).zip(out.chunks_mut(2 * columns).zip(sums)) {
            while next < rows.min(row + 5) { flow(next, &mut held[next % 9 * 4 * columns..][..4 * columns]); next += 1 }
            let line = |row: usize, k: usize| &held[(row % 9 * 4 + k) * columns..][..columns];
            out.fill(0.0);
            for (k, out) in out.chunks_mut(columns).enumerate() {
                along::<TRANSPOSE>(line(row, k), out);
                across::<TRANSPOSE>(row, rows - 1, |i| line(i, 2 + k), out);
            }
            *sum = done(row, out);
        }
    });
}

/// Means over the pixels nearby, with a Gaussian of this width, for all lines but the last. That is the weight of the pixels,
/// and in the result the sum of the weights.
pub(super) fn nearby(mut values: Lines, width: f64) -> Lines {
    let (lines, columns, pixels) = (values.lines, values.columns, values.of.len() / values.lines);
    let (rows, reach) = (pixels / columns, (4.0 * width) as usize);
    let bell: Vec<f32> = (0..=reach).map(|i| (-0.5 * (i as f64 / width).powi(2)).exp() as f32).collect();
    each(values.rows(), |row| {
        let (values, weight) = row.split_at_mut((lines - 1) * columns);
        for values in values.chunks_mut(columns) { for (v, w) in values.iter_mut().zip(&*weight) { *v *= w } }
    });
    let across = Lines::new(lines, columns, pixels).fill(|row, out| for (k, out) in out.chunks_mut(columns).enumerate() {
        let of = values.line(row, k);
        add(out, bell[0], of);
        for (j, &w) in bell.iter().enumerate().take(columns).skip(1) { add(&mut out[j..], w, of); add(out, w, &of[j..]) }
    });
    values.fill(|row, out| {
        out.fill(0.0);
        for i in row.saturating_sub(reach)..(row + reach + 1).min(rows) { add(out, bell[i.abs_diff(row)], &across.of[i * lines * columns..][..lines * columns]) }
        let (values, weight) = out.split_at_mut((lines - 1) * columns);
        for values in values.chunks_mut(columns) { for (v, w) in values.iter_mut().zip(&*weight) { *v /= if *w > 0.0 { *w } else { 1.0 } } }
    })
}

/// Moves `m` towards the one whose changes explain the data and stay about as large as the prior expects, by conjugate
/// gradients. The `first` round uses only `A + i B`, the others `A` and `B`.
fn improve(seen: &[Seen], columns: usize, steps: usize, first: bool, sign: f32, m: &mut Lines) {
    let (pixels, rows) = (seen.len(), seen.len() / columns);
    let near = nearby(Lines::new(4, columns, pixels).fill(|row, out| for (c, Seen { a, b, noise }) in seen[row * columns..][..columns].iter().enumerate() {
        // What `A + i B` shows, or all.
        let size = if first { (a[0] - sign * b[1]).powi(2) + (a[1] + sign * b[0]).powi(2) } else { a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1] };
        for (k, v) in [noise[0], noise[1], size, f32::from(noise[0] > 0.0)].into_iter().enumerate() { out[k * columns + c] = v }
    }), NEARBY);
    // Weights of the data along x and y, and of the prior. The first round sees both together with the noise of both.
    // The noise of the better pair of views sets the smallest changes, so that a dim view cannot pass for tissue.
    let weights = |row: usize, c: usize| -> ([f32; 2], f32) {
        let ([a, b, size, inside], s) = ([0, 1, 2, 3].map(|k: usize| near.line(row, k)[c]), &seen[row * columns + c]);
        if inside == 0.0 { return ([0.0; 2], 0.0) }
        let data = if s.noise[0] == 0.0 { [0.0; 2] } else if first { [1.0 / (a + b); 2] } else { [1.0 / a, 1.0 / b] };
        let least = 2.0 * LEAST * a.min(b);
        (data, if first { 1.0 } else { 2.0 } / (size - a - b).max(least))
    };
    // How much the changes along x and y weigh, and what mixes the two in the first round.
    let firm = Lines::new(3, columns, pixels).fill(|row, out| for c in 0..columns {
        let (data, prior) = weights(row, c);
        for (k, v) in [data[0] + prior, data[1] + prior, if first { sign * data[0] } else { 0.0 }].into_iter().enumerate() { out[k * columns + c] = v }
    });
    // The inverse of the diagonal.
    let turn = Lines::new(1, columns, pixels).fill(|row, out| {
        along::<SQUARES>(firm.line(row, 0), out);
        across::<SQUARES>(row, rows - 1, |i| firm.line(i, 1), out);
        for o in out { *o = if *o > 0.0 { 1.0 / *o } else { 0.0 } }
    });
    let (mut left, mut step, mut bent, mut sums) = (Lines::new(2, columns, pixels), Lines::new(2, columns, pixels), Lines::new(2, columns, pixels), vec![0.0f64; rows]);
    let now = &*m;
    back(|row, flow| {
        changes(now, row, flow);
        weigh(&firm, row, flow);
        for c in 0..columns {
            let (Seen { a, b, .. }, (w, _)) = (seen[row * columns + c], weights(row, c));
            let mix = if first { sign * w[0] } else { 0.0 };
            let want = [w[0] * a[0] - mix * b[1], w[0] * a[1] + mix * b[0], w[1] * b[0] + mix * a[1], w[1] * b[1] - mix * a[0]];
            for (k, want) in want.into_iter().enumerate() { flow[k * columns + c] = want - flow[k * columns + c] }
        }
    }, &mut left, &mut sums, |row, left| size(turn.line(row, 0), left));
    let mut now: f64 = sums.iter().sum();
    // Every pixel adds about 1 to this if its data are pure noise. Far below that, only rounding errors are left.
    let done = 1e-8 * now.max(pixels as f64);
    let mut keep = 0.0;
    for _ in 0..steps {
        if !(now > done) { break }
        each(step.rows().zip(left.rows()).enumerate(), |(row, (step, left))| onward(step, left, turn.line(row, 0), keep));
        back(|row, flow| { changes(&step, row, flow); weigh(&firm, row, flow) }, &mut bent, &mut sums, |row, bent| dot(&step.of[2 * row * columns..][..2 * columns], bent));
        let curve: f64 = sums.iter().sum();
        if !(curve > 0.0 && curve < f64::INFINITY) { break }
        let far = (now / curve) as f32;
        each(m.rows().zip(left.rows()).zip(&mut sums).enumerate(), |(row, ((m, left), sum))| {
            let part = |of: &Lines| 2 * row * of.columns..2 * (row + 1) * of.columns;
            add(m, far, &step.of[part(&step)]);
            add(left, -far, &bent.of[part(&bent)]);
            *sum = size(turn.line(row, 0), left);
        });
        let new: f64 = sums.iter().sum();
        keep = (new / now) as f32;
        now = new;
    }
}
wide! {
/// Weighs the changes of a row.
fn weigh [] [] (firm: &Lines, row: usize, flow: &mut [f32]) {
    let n = firm.columns;
    let [a, b, mix] = [0, 1, 2].map(|k: usize| firm.line(row, k));
    let (x, y) = flow.split_at_mut(2 * n);
    let ((x0, x1), (y0, y1)) = (x.split_at_mut(n), y.split_at_mut(n));
    let (x1, y0, y1) = (&mut x1[..n], &mut y0[..n], &mut y1[..n]);
    for i in 0..n {
        let (p, q, r, s) = (x0[i], x1[i], y0[i], y1[i]);
        (x0[i], x1[i]) = (a[i] * p - mix[i] * s, a[i] * q + mix[i] * r);
        (y0[i], y1[i]) = (b[i] * r + mix[i] * q, b[i] * s - mix[i] * p);
    }
} }
wide! {
fn add [] [] (to: &mut [f32], factor: f32, of: &[f32]) { for (t, o) in to.iter_mut().zip(of) { *t += factor * o } }
}
wide! {
/// The next step of the solver.
fn onward [] [] (step: &mut [f32], left: &[f32], turn: &[f32], keep: f32) {
    for (step, left) in step.chunks_mut(turn.len()).zip(left.chunks(turn.len())) { for ((s, l), t) in step.iter_mut().zip(left).zip(turn) { *s = t * l + keep * *s } }
} }
wide! {
fn dot [] [] (a: &[f32], b: &[f32]) -> f64 {
    let mut sum = [0.0; L];
    for (a, b) in a.chunks(L).zip(b.chunks(L)) { let (a, b) = (load(a), load(b)); for l in 0..L { sum[l] += a[l] * b[l] } }
    sum.iter().sum()
} }
wide! {
/// Sum of the squares of both lines of `left`, weighed with `turn`.
fn size [] [] (turn: &[f32], left: &[f32]) -> f64 {
    let mut sum = [0.0; L];
    for left in left.chunks(turn.len()) { for (t, v) in turn.chunks(L).zip(left.chunks(L)) { let (t, v) = (load(t), load(v)); for l in 0..L { sum[l] += t[l] * v[l] * v[l] } } }
    sum.iter().sum()
} }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn back_is_the_transpose_of_changes() {
        let mut state = 1u32;
        let mut next = || { state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (state >> 16) as f32 / 65536.0 - 0.5 };
        for (rows, columns) in [(1, 1), (1, 2), (2, 5), (7, 3), (12, 20), (70, 33)] {
            let mut lines = |k: usize| { let mut l = Lines::new(k, columns, rows * columns); l.of.fill_with(&mut next); l };
            let (m, g, mut turned, mut sums) = (lines(2), lines(4), lines(2), vec![0.0; rows]);
            let slopes = Lines::new(4, columns, rows * columns).fill(|row, out| changes(&m, row, out));
            back(|row, flow| flow.copy_from_slice(&g.of[row * 4 * columns..][..4 * columns]), &mut turned, &mut sums, |_, _| 0.0);
            let (there, here) = (dot(&slopes.of, &g.of), dot(&m.of, &turned.of));
            assert!((there - here).abs() < 1e-4, "{rows} by {columns}: {there} {here}");
        }
        // A plane has the same slope everywhere, up to the border.
        let plane = Lines::new(2, 20, 12 * 20).fill(|row, out| for c in 0..20 { (out[c], out[20 + c]) = (0.5 * row as f32, 0.25 * c as f32) });
        for row in 0..12 {
            let mut out = [0.0; 4 * 20];
            changes(&plane, row, &mut out);
            for (i, v) in out.iter().enumerate() { assert!((v - [0.0, 0.25, 0.5, 0.0][i / 20]).abs() < 1e-3, "row {row}, number {i}: {v}") }
        }
    }
}
