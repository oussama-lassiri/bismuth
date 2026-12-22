//! Takes the sideways way of slanted light out of tilted measurements.
//!
//! Light that is tilted by 3.9 degrees moves sideways by 4 µm on its way through 60 µm of tissue, two pixels of the LMP-3D.
//! Fibres at the bottom and at the top of a section therefore shift against each other from view to view. A fit that takes
//! the views as images of the same tissue reads this shift as inclination wherever the tissue changes from pixel to pixel.
//!
//! Views from opposite sides tell the two apart. Let `D` be the delay of a view times `exp(2 i direction)`, `w` the part
//! of the fibre axis in the plane as a complex number and `Z` the part out of it. Half the difference of the views tilted
//! towards 0 and 180 degrees is, to first order, `A = 2 t Z w + dm/dx`, and that of 90 and 270 degrees
//! `B = 2 i t Z w + dm/dy`. Here `t` is the tilt, and `m` the first moment of the signal over the depth, times `t`. The
//! inclination cancels in `A + i B = dm/dx + i dm/dy`: this sum shows the shift alone. It gives the changes of `m`
//! without knowing how far the light moves, how thick the section is or how strongly it refracts. Subtracting them from
//! the views leaves the inclination.
//!
//! That holds for smooth, small shifts of layers that turn the light little. Which way the light moves only changes the
//! sign of `m`.
//!
//! The first round takes `m` from `A + i B`. The next ones subtract the inclination found so far from `A` and `B` and use
//! both. Every round solves for `m` by least squares, with a prior that its changes are about as
//! large as those seen nearby. That keeps noise out of calm tissue.
use super::tilt::{self, Fibre, Setup};
use super::{each, CHUNK};
use core::f64::consts::{FRAC_PI_2, PI};

const ROUNDS: usize = 3;
/// Steps of the solver in every round.
const STEPS: usize = 30;
/// Width of the Gaussian that says what is nearby, in pixels.
const NEARBY: f64 = 2.0;
/// The smallest changes that the prior expects: their square as a multiple of the noise.
const LEAST: f32 = 3.0;

type Pair = [f32; 2]; // a complex number
/// `A` and `B` of a pixel, and the variances of their noise: 0 where no light was measured or a view is almost saturated.
/// `B` belongs to the direction in which the rows follow each other.
#[derive(Clone, Copy, Default)]
struct Seen { a: Pair, b: Pair, noise: [f32; 2] }
/// Delays above this are too uncertain: 1.3 of the 1.57 radians of a quarter wave.
const MOST: f64 = 1.3;

/// The images without the sideways way of the light, in the order of `images`, for [`tilt::fit`] or
/// [`tilt::fit_together`]. The flat view stays as it is. Neighbouring pixels share a part of their noise afterwards.
///
/// `setup` must be a flat view and four tilted by one angle towards 0, 90, 180 and 270 degrees, as [`Setup::five`] makes
/// them. `images` must show a single section with rows of `columns` pixels that run towards 0 degrees. The rows follow each
/// other towards 90 degrees, or towards 270 with `down`, as on a screen where angles count counterclockwise. The wrong
/// choice does harm. `radius` and `limit` are those of `fit_together`, which finds the inclination between the rounds.
pub fn upright<T: Copy + Into<f64> + Sync>(setup: &Setup, images: &[T], columns: usize, down: bool, radius: usize, limit: f64) -> Vec<f32> {
    let five = Setup::five(setup.tilts.last().map_or(0.0, |t| t.0), setup.angles, setup.gain);
    let same = setup.tilts.iter().zip(&five.tilts).all(|(a, b)| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
    assert!(setup.tilts.len() == 5 && same && setup.tilts[1].0 > 0.0, "bismuth::pli: a flat view and four tilted by one angle towards 0, 90, 180 and 270 degrees needed");
    assert!((3..=100_000).contains(&setup.angles) && setup.gain > 0.0 && setup.gain < f64::INFINITY, "bismuth::pli: 3 to 100000 angles and a positive gain needed");
    let pixels = images.len() / (5 * setup.angles);
    assert!(columns > 0 && pixels % columns == 0 && images.len() == 5 * setup.angles * pixels, "bismuth::pli: the images must consist of full rows");
    let waves: Vec<[f64; 2]> = (0..setup.angles).map(|i| 2.0 * (PI * i as f64 / setup.angles as f64 + setup.offset)).map(|a| [a.sin(), -a.cos()]).collect();
    let sign = if down { -1.0 } else { 1.0 };
    let mut seen = vec![Seen::default(); pixels];
    each(seen.chunks_mut(CHUNK).enumerate(), |(c, seen)| for (i, s) in seen.iter_mut().enumerate() {
        let [flat, views @ ..] = [0, 1, 2, 3, 4].map(|q| view(images, pixels, q, c * CHUNK + i, &waves));
        if [flat].iter().chain(&views).all(|v| v.0 > 0.0 && v.0 < f64::INFINITY && v.1[0].hypot(v.1[1]) < MOST) {
            let half = |q: usize, sign: f64| [0, 1].map(|k: usize| (sign * (views[q].1[k] - views[q + 2].1[k]) / 2.0) as f32);
            let noise = |(mean, d): (f64, [f64; 2])| setup.gain / (setup.angles as f64 * mean * d[0].hypot(d[1]).cos().powi(2));
            *s = Seen { a: half(0, 1.0), b: half(1, sign), noise: [0, 1].map(|q| (noise(views[q]) + noise(views[q + 2])) as f32) };
        }
    });
    let (mut moment, mut out) = (vec![[0.0; 2]; pixels], Vec::new());
    for round in 0..ROUNDS {
        let rest = if round == 0 { seen.clone() } else { without_slope(setup, &seen, &tilt::fit_together(setup, &out, columns, radius, limit), sign) };
        improve(&rest, columns, round == 0, sign as f32, &mut moment);
        out = without_shift(images, &waves, &seen, &moment, columns, sign);
    }
    out
}

/// Mean of a view and its delay, cut where it is almost a quarter wave.
#[inline(always)]
fn view<T: Copy + Into<f64>>(images: &[T], pixels: usize, tilt: usize, at: usize, waves: &[[f64; 2]]) -> (f64, [f64; 2]) {
    let (mut sum, mut u) = (0.0, [0.0; 2]);
    for (i, w) in waves.iter().enumerate() {
        let v: f64 = images[(tilt * waves.len() + i) * pixels + at].into();
        (sum, u) = (sum + v, [u[0] + w[0] * v, u[1] + w[1] * v]);
    }
    let u = u.map(|u| 2.0 * u / sum);
    let r = u[0].hypot(u[1]);
    (sum / waves.len() as f64, u.map(|u| if r > 1e-6 { u * r.min(0.98).asin() / r } else { u }))
}
/// The signal of a delay.
fn signal(d: [f64; 2]) -> [f64; 2] {
    let r = d[0].hypot(d[1]);
    d.map(|d| if r > 1e-6 { d * r.min(FRAC_PI_2).sin() / r } else { d })
}

/// What the inclination of the fibres found so far leaves of `A` and `B`.
fn without_slope(setup: &Setup, seen: &[Seen], fibres: &[Fibre], sign: f64) -> Vec<Seen> {
    let (s, k) = setup.tilts[1].0.sin_cos();
    let mut out = seen.to_vec();
    each(out.chunks_mut(CHUNK).zip(fibres.chunks(CHUNK)), |(out, fibres)| for (o, f) in out.iter_mut().zip(fibres).filter(|(_, f)| f.pixels > 0.0) {
        let ((y, x), (z, across)) = (f64::from(f.direction).sin_cos(), f64::from(f.inclination).sin_cos());
        let size = PI / k * f64::from(f.thickness) * s * z * across;
        for (o, slope) in o.a.iter_mut().zip([k * x, y]) { *o -= (size * slope) as f32 }
        for (o, slope) in o.b.iter_mut().zip([-k * y, x]) { *o -= (sign * size * slope) as f32 }
    });
    out
}

/// The images after the changes of `moment` were taken from the delays of the tilted views.
fn without_shift<T: Copy + Into<f64> + Sync>(images: &[T], waves: &[[f64; 2]], seen: &[Seen], moment: &[Pair], columns: usize, sign: f64) -> Vec<f32> {
    let (n, pixels) = (waves.len(), moment.len());
    let mut out: Vec<f32> = images.iter().map(|&v| v.into() as f32).collect();
    // The parts of all tilted images that belong to one row.
    let mut rows: Vec<Vec<&mut [f32]>> = (0..pixels / columns).map(|_| Vec::with_capacity(4 * n)).collect();
    for image in out[n * pixels..].chunks_mut(pixels.max(1)) { for (row, part) in rows.iter_mut().zip(image.chunks_mut(columns)) { row.push(part) } }
    each(rows.iter_mut().enumerate(), |(row, parts)| for column in 0..columns {
        if seen[row * columns + column].noise[0] == 0.0 { continue }
        let [x, y] = changes(moment, columns, row, column);
        for (q, (by, sign)) in [(x, -1.0), (y, -sign), (x, 1.0), (y, sign)].into_iter().enumerate() {
            let (mean, delay) = view(images, pixels, q + 1, row * columns + column, waves);
            let (old, new) = (signal(delay), signal([0, 1].map(|k: usize| delay[k] + sign * f64::from(by[k]))));
            for (w, part) in waves.iter().zip(&mut parts[q * n..][..n]) {
                part[column] = (f64::from(part[column]) + mean * (w[0] * (new[0] - old[0]) + w[1] * (new[1] - old[1]))).max(0.0) as f32;
            }
        }
    });
    out
}

/// Weights of the differences between the pixels 1, 2, 3 and 4 steps to both sides that make up a slope. The last ones are
/// exact for wide structures and within 5% for waves down to 2.7 pixels, where half the difference of the next pixels falls
/// short by 70%. Towards the border there is less and less room. The first one is for the last pixel, which can only be
/// compared with the pixel before it.
const SLOPE: [[f32; 4]; 5] = [[1.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [2.0 / 3.0, -1.0 / 12.0, 0.0, 0.0], [0.75, -0.15, 1.0 / 60.0, 0.0], [0.93338, -0.37513, 0.16433, -0.04403]];
#[inline(always)]
fn slope(i: usize, last: usize) -> &'static [f32; 4] { &SLOPE[i.min(last - i).min(4)] }
/// Changes of `m` along the row and from row to row.
#[inline(always)]
fn changes(m: &[Pair], columns: usize, row: usize, column: usize) -> [Pair; 2] {
    let at = row * columns + column;
    [(column, columns - 1, 1), (row, m.len() / columns - 1, columns)].map(|(i, last, step)| {
        let (weights, room) = (slope(i, last), i.min(last - i).max(1));
        let mut sum = [0.0; 2];
        for (j, w) in weights.iter().enumerate() {
            let far = (j + 1).min(room);
            for k in 0..2 { sum[k] += w * (m[at + far.min(last - i) * step][k] - m[at - far.min(i) * step][k]) }
        }
        sum
    })
}
/// The transpose of [`changes`].
#[inline(always)]
fn back(g: &[[Pair; 2]], columns: usize, row: usize, column: usize) -> Pair {
    let (at, mut sum) = (row * columns + column, [0.0; 2]);
    for (d, i, last, step) in [(0, column, columns - 1, 1), (1, row, g.len() / columns - 1, columns)] {
        for j in 1..=4 {
            if i >= j { let w = slope(i - j, last)[j - 1]; for k in 0..2 { sum[k] += w * g[at - j * step][d][k] } }
            if i + j <= last { let w = slope(i + j, last)[j - 1]; for k in 0..2 { sum[k] -= w * g[at + j * step][d][k] } }
        }
        let end = f32::from(i == last) - f32::from(i == 0);
        for k in 0..2 { sum[k] += end * g[at][d][k] }
    }
    sum
}

/// Means of the first numbers over the pixels nearby, with a Gaussian of this width. The last is the weight of the pixel, and
/// in the result the sum of the weights.
pub(super) fn nearby(mut values: Vec<[f32; 4]>, columns: usize, width: f64) -> Vec<[f32; 4]> {
    let reach = (4.0 * width) as usize;
    let bell: Vec<f32> = (0..=reach).map(|i| (-0.5 * (i as f64 / width).powi(2)).exp() as f32).collect();
    let (mut across, rows) = (vec![[0.0f32; 4]; values.len()], values.len() / columns);
    each(across.chunks_mut(columns).zip(values.chunks(columns)), |(out, row)| for (i, o) in out.iter_mut().enumerate() {
        for j in i.saturating_sub(reach)..(i + reach + 1).min(columns) {
            let (v, w) = (row[j], bell[i.abs_diff(j)] * row[j][3]);
            *o = [o[0] + w * v[0], o[1] + w * v[1], o[2] + w * v[2], o[3] + w];
        }
    });
    each(values.chunks_mut(columns).enumerate(), |(i, out)| {
        out.fill([0.0; 4]);
        for j in i.saturating_sub(reach)..(i + reach + 1).min(rows) {
            let w = bell[i.abs_diff(j)];
            for (o, v) in out.iter_mut().zip(&across[j * columns..][..columns]) { for k in 0..4 { o[k] += w * v[k] } }
        }
        for o in out.iter_mut().filter(|o| o[3] > 0.0) { *o = [o[0] / o[3], o[1] / o[3], o[2] / o[3], o[3]] }
    });
    values
}

/// Moves `m` towards the one whose changes explain the data and stay about as large as the prior expects, by conjugate
/// gradients. The `first` round uses only `A + i B`, the others `A` and `B`.
fn improve(seen: &[Seen], columns: usize, first: bool, sign: f32, m: &mut [Pair]) {
    // Weighs changes along x and y. `mix` leaves only what `A + i B` shows of them.
    let weigh = |w: [f32; 2], mix: f32, [x, y]: [Pair; 2]| {
        let mix = mix * sign;
        [[w[0] * x[0] - mix * y[1], w[0] * x[1] + mix * y[0]], [w[1] * y[0] + mix * x[1], w[1] * y[1] - mix * x[0]]]
    };
    let power = |[x, y]: [Pair; 2]| x[0] * x[0] + x[1] * x[1] + y[0] * y[0] + y[1] * y[1];
    let near = nearby(seen.iter().map(|s| {
        let size = if first { power(weigh([1.0; 2], 1.0, [s.a, s.b])) / 2.0 } else { power([s.a, s.b]) };
        [s.noise[0], s.noise[1], size, f32::from(s.noise[0] > 0.0)]
    }).collect(), columns, NEARBY);
    // Weights of the data along x and y, and of the prior. The first round sees both together with the noise of both.
    // The noise of the better pair of views sets the smallest changes, so that a dim view cannot pass for tissue.
    let weights: Vec<([f32; 2], f32)> = seen.iter().zip(&near).map(|(s, &[a, b, size, inside])| {
        if inside == 0.0 { return ([0.0; 2], 0.0) }
        let data = if s.noise[0] == 0.0 { [0.0; 2] } else if first { [1.0 / (a + b); 2] } else { [1.0 / a, 1.0 / b] };
        let least = 2.0 * LEAST * a.min(b);
        (data, if first { 1.0 } else { 2.0 } / (size - a - b).max(least))
    }).collect();
    let mix = |data: [f32; 2]| if first { data[0] } else { 0.0 };
    let all = |(data, prior): ([f32; 2], f32)| data.map(|d| d + prior);
    let mut flow = vec![[[0.0; 2]; 2]; m.len()];
    let now = &*m;
    each(flow.chunks_mut(columns).enumerate(), |(row, flow)| for (column, f) in flow.iter_mut().enumerate() {
        let (s, w) = (&seen[row * columns + column], weights[row * columns + column]);
        let (want, have) = (weigh(w.0, mix(w.0), [s.a, s.b]), weigh(all(w), mix(w.0), changes(now, columns, row, column)));
        *f = [0, 1].map(|d: usize| [0, 1].map(|k: usize| want[d][k] - have[d][k]));
    });
    // Every number of the state belongs to one pixel: what is left to explain, the step, and the inverse of the diagonal.
    #[derive(Clone, Copy)]
    struct State { left: Pair, turn: f32 }
    impl State {
        fn size(&self) -> f64 { f64::from(self.turn) * (f64::from(self.left[0]).powi(2) + f64::from(self.left[1]).powi(2)) }
    }
    let mut state = vec![State { left: [0.0; 2], turn: 0.0 }; m.len()];
    let last = m.len() / columns;
    let mut sums = vec![0.0f64; last];
    each(state.chunks_mut(columns).zip(&mut sums).enumerate(), |(row, (state, sum))| for (column, s) in state.iter_mut().enumerate() {
        let (at, mut around) = (row * columns + column, 0.0);
        for (d, i, end, step) in [(0, column, columns - 1, 1), (1, row, last - 1, columns)] {
            for j in 1..=4 {
                if i >= j { around += slope(i - j, end)[j - 1].powi(2) * all(weights[at - j * step])[d] }
                if i + j <= end { around += slope(i + j, end)[j - 1].powi(2) * all(weights[at + j * step])[d] }
            }
            if (i == 0) != (i == end) { around += all(weights[at])[d] }
        }
        *s = State { left: back(&flow, columns, row, column), turn: if around > 0.0 { 1.0 / around } else { 0.0 } };
        *sum += s.size();
    });
    let mut size: f64 = sums.iter().sum();
    // Every pixel adds about 1 to this if its data are pure noise. Far below that, only rounding errors are left.
    let done = 1e-8 * size.max(m.len() as f64);
    let mut step: Vec<Pair> = state.iter().map(|s| s.left.map(|v| s.turn * v)).collect();
    let mut bent = vec![[0.0f32; 2]; m.len()];
    for _ in 0..STEPS {
        if !(size > done) { break }
        each(flow.chunks_mut(columns).enumerate(), |(row, flow)| for (column, f) in flow.iter_mut().enumerate() {
            let w = weights[row * columns + column];
            *f = weigh(all(w), mix(w.0), changes(&step, columns, row, column));
        });
        each(bent.chunks_mut(columns).zip(&mut sums).enumerate(), |(row, (bent, sum))| {
            *sum = 0.0;
            for (column, b) in bent.iter_mut().enumerate() {
                *b = back(&flow, columns, row, column);
                let p = step[row * columns + column];
                *sum += f64::from(p[0]) * f64::from(b[0]) + f64::from(p[1]) * f64::from(b[1]);
            }
        });
        let curve: f64 = sums.iter().sum();
        if !(curve > 0.0 && curve < f64::INFINITY) { break }
        let far = (size / curve) as f32;
        each(m.chunks_mut(columns).zip(state.chunks_mut(columns)).zip(step.chunks(columns).zip(bent.chunks(columns))).zip(&mut sums), |(((m, state), (step, bent)), sum)| {
            *sum = 0.0;
            for (((m, s), p), b) in m.iter_mut().zip(state).zip(step).zip(bent) {
                for k in 0..2 { m[k] += far * p[k]; s.left[k] -= far * b[k] }
                *sum += s.size();
            }
        });
        let new: f64 = sums.iter().sum();
        let keep = (new / size) as f32;
        size = new;
        each(step.chunks_mut(columns).zip(state.chunks(columns)), |(step, state)| for (p, s) in step.iter_mut().zip(state) { for k in 0..2 { p[k] = s.turn * s.left[k] + keep * p[k] } });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn back_is_the_transpose_of_changes() {
        let mut state = 1u32;
        let mut next = || { state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (state >> 16) as f32 / 65536.0 - 0.5 };
        for (rows, columns) in [(1, 1), (1, 2), (2, 5), (7, 3), (12, 20)] {
            let m: Vec<Pair> = (0..rows * columns).map(|_| [next(), next()]).collect();
            let g: Vec<[Pair; 2]> = (0..rows * columns).map(|_| [[next(), next()], [next(), next()]]).collect();
            let dot = |a: Pair, b: Pair| f64::from(a[0]) * f64::from(b[0]) + f64::from(a[1]) * f64::from(b[1]);
            let (mut there, mut here) = (0.0, 0.0);
            for row in 0..rows { for column in 0..columns {
                let (c, at) = (changes(&m, columns, row, column), row * columns + column);
                there += dot(c[0], g[at][0]) + dot(c[1], g[at][1]);
                here += dot(m[at], back(&g, columns, row, column));
            } }
            assert!((there - here).abs() < 1e-5, "{rows} by {columns}: {there} {here}");
        }
        // A plane has the same slope everywhere, up to the border.
        let plane: Vec<Pair> = (0..12 * 20).map(|i| [0.5 * (i / 20) as f32, 0.25 * (i % 20) as f32]).collect();
        for i in 0..12 * 20 {
            let [x, y] = changes(&plane, 20, i / 20, i % 20);
            assert!((x[1] - 0.25).abs() < 1e-3 && x[0].abs() < 1e-3 && (y[0] - 0.5).abs() < 1e-3 && y[1].abs() < 1e-3, "{i}: {x:?} {y:?}");
        }
    }
}
