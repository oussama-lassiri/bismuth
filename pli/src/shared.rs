//! Fibres of single pixels with help from their neighbours, for tissue that changes from pixel to pixel.
//!
//! [`super::tilt::fit_together`] fits pixels together that show the same fibre. In real sections few neighbours do: the direction
//! changes from pixel to pixel. But the direction is what a pixel shows well on its own. What it hardly shows is the slope,
//! because a tilt of a few degrees changes its signal little. So the two parts of a fibre are learned from the neighbours
//! one after the other, and neighbours with other directions still help with the slope. That they can improve the slope alone
//! is an idea from the lab notebook of this project.
//!
//! 1. The part in the plane, as the delay `q = w²` of the flat view, where `w` is the part of `v = sqrt(thickness) * axis` in
//!    the plane as a complex number. The noise of `q` hardly depends on the tissue.
//! 2. With `w` known, the part `z` of `v` out of the plane that suits all views of a pixel best, and its variance.
//! 3. That part again, from the neighbours.
//!
//! In 1 and 3 a neighbour counts as much as 1 / (variance of its noise + square of its likely difference). The
//! neighbourhood grows from round to round, and every round judges the differences by what the last one found. So the borders
//! of thin sheets show up before the neighbourhood reaches across them (the idea of propagation-separation, J. Polzehl and
//! V. Spokoiny, Probab. Theory Relat. Fields 135, 2006). At the end the neighbours predict the pixel without its own part,
//! and the pixel moves towards that as far as its noise is larger than the usual error of such predictions nearby (J.-S. Lee,
//! IEEE Trans. Pattern Anal. Mach. Intell. 2, 1980). Tissue that only looks noisy keeps its texture this way.
//!
//! What neighbours have in common in their noise, and how much worse the views fit together than their noise allows, are
//! measured from the images. Both go into the error bars.
use super::slant::nearby;
use super::tilt::{phase, prepare, reduce, solve, Fibre, Form, Frame, Setup, DARK};
use super::{each, lane, load, Lane, L};
use std::f32::consts::PI;

/// Fibres with different directions differ in `z` as well. The square of that is about this share of their squared distance
/// in the plane.
const BLUR: f32 = 0.5;
/// Squared differences up to this multiple of their noise pass for noise.
const NOISE: f32 = 2.0;
/// From this multiple on the neighbour is likely to be another structure and counts less and less.
const OTHER: f32 = 8.0;
/// Width of the Gaussian over which predictions are compared with the pixels.
const USUAL: f64 = 4.0;
/// Width of the Gaussian over which the misfit of the views is averaged.
const MISFIT: f64 = 2.0;
/// How well the usual error of the predictions is known, as a share of the noise: the standard error of a variance from the
/// pixels under its Gaussian, sqrt(2 / (4 pi USUAL²)). Slow bends of the fibres hide in it, so it goes into the error bars.
const UNSURE: f32 = 0.1;
/// Variance of what is not known. Its square root is far above any value.
const UNKNOWN: f32 = 1e20;
/// Smallest variance. No camera is that good, and smaller numbers could overflow in the weights.
const LEAST: f64 = 1e-12;

/// Numbers per pixel, one line of a row after the other.
struct Lines { of: Vec<f32>, lines: usize, columns: usize }
impl Lines {
    fn new(lines: usize, columns: usize, pixels: usize) -> Self { Self { of: vec![0.0; lines * pixels], lines, columns } }
    #[inline(always)]
    fn line(&self, row: usize, k: usize) -> &[f32] { &self.of[(row * self.lines + k) * self.columns..][..self.columns] }
    /// Computes every row with `f`.
    fn fill(mut self, f: impl Fn(usize, &mut [f32]) + Sync) -> Self {
        each(self.of.chunks_mut(self.lines * self.columns).enumerate(), |(row, out)| f(row, out));
        self
    }
}

/// Fits every pixel with help from the neighbours up to `radius` pixels away. `images` must show a single section with rows
/// of `columns` pixels: all rows count as neighbours of the next.
///
/// Take views that [`super::slant::upright`] has corrected, of sections that turn the light by a quarter wave at most
/// (`thickness` up to 1). Of the results, `deviation` is that of the pixel alone, and `pixels` says how many times smaller
/// the variance of the part out of the plane is than from the pixel alone.
///
/// Slopes of 80 to 85 degrees come out too flat in tissue that turns the light little, though better than from single
/// pixels. Sheets of two or three pixels can vanish in tissue with a weak signal if they differ from it only in slope, and
/// their error bars do not show it. A small `radius` is safer for these.
pub fn fit_shared<T: Copy + Into<f64> + Sync>(setup: &Setup, images: &[T], columns: usize, radius: usize) -> Vec<Fibre> {
    let (frames, waves, pixels) = prepare(setup, images);
    assert!(columns > 0 && pixels % columns == 0, "bismuth::pli: the images must consist of full rows");
    assert!((1..=50).contains(&radius), "bismuth::pli: a radius of 1 to 50 needed");
    let tilts = frames.len();
    // Of every pixel alone: the part in the plane, its noise, the misfit of the views, the deviation, the part out of the
    // plane, and the forms of the tilts.
    let alone = Lines::new(6 + 5 * tilts, columns, pixels).fill(|row, out| {
        let mut forms = vec![Form::default(); tilts];
        for from in (0..columns).step_by(L) {
            let count = L.min(columns - from);
            let lit = reduce(images, pixels, row * columns + from, count, &waves, setup.gain, &mut forms);
            let (v, error, _) = solve(&frames, &forms);
            let (noise, misfit) = plain(&forms, &v, &error);
            let mut put = |k: usize, part: &Lane, dark: f32| for l in 0..count { out[k * columns + from + l] = if lit[l] { part[l] as f32 } else { dark } };
            put(0, &lane(|l| v[0][l] * v[0][l] - v[1][l] * v[1][l]), 0.0);
            put(1, &lane(|l| 2.0 * v[0][l] * v[1][l]), 0.0);
            put(2, &noise.map(|n| n.max(LEAST)), UNKNOWN);
            put(3, &misfit, 0.0);
            put(4, &error, 0.0);
            put(5, &lane(|l| if v[0][l] < 0.0 { -v[2][l] } else { v[2][l] }), 0.0);
            for (t, f) in forms.iter().enumerate() { for (k, part) in f.a.iter().chain(&f.b).enumerate() { put(6 + t * 5 + k, part, 0.0) } }
        }
    });
    let lit = |row: usize, column: usize| alone.line(row, 2)[column] < UNKNOWN;
    let common = in_common(images, &waves, tilts, columns, lit);
    // How much larger the errors are than the noise explains: 1 where the views suit each other.
    let misfit = nearby((0..pixels).map(|i| {
        let (row, column) = (i / columns, i % columns);
        [alone.line(row, 3)[column].min(20.0), 0.0, 0.0, f32::from(lit(row, column))]
    }).collect(), columns, MISFIT);
    let worse = |row: usize, column: usize| misfit[row * columns + column][0].max(1.0);
    let flat = Lines::new(3, columns, pixels).fill(|row, out| {
        for (k, out) in out.chunks_mut(columns).enumerate() { out.copy_from_slice(alone.line(row, k)) }
        for (c, noise) in out[2 * columns..].iter_mut().enumerate().filter(|&(c, _)| lit(row, c)) { *noise *= worse(row, c) }
    });
    let flat = learn::<2>(&flat, &flat, common, radius);
    // From here on the part in the plane is `w`, the root of the delay.
    let plane = Lines::new(3, columns, pixels).fill(|row, out| for c in 0..columns {
        let [a, b, noise] = [0, 1, 2].map(|k: usize| flat.line(row, k)[c]);
        let [x, y] = root(a, b);
        for (k, v) in [x, y, noise / (4.0 * a.hypot(b).max(noise.sqrt()))].into_iter().enumerate() { out[k * columns + c] = v }
    });
    let steep = Lines::new(2, columns, pixels).fill(|row, out| {
        let mut forms = vec![Form::default(); tilts];
        for from in (0..columns).step_by(L) {
            let read = |lines: &Lines, k: usize| load(&lines.line(row, k)[from..]);
            for (t, f) in forms.iter_mut().enumerate() {
                let part = |k: usize| read(&alone, 6 + t * 5 + k);
                *f = Form { a: [part(0), part(1), part(2)], b: [part(3), part(4)], c: [0.0; L] };
            }
            let (w, q, z) = ([read(&plane, 0), read(&plane, 1)], [read(&alone, 0), read(&alone, 1)], read(&alone, 5));
            // The same side as in the fit of the pixel alone, whose root may be the other one.
            let first = lane(|l| { let [x, y] = root(q[0][l] as f32, q[1][l] as f32).map(f64::from); if x * w[0][l] + y * w[1][l] < 0.0 { -z[l] } else { z[l] } });
            let (z, sure) = slope(&frames, &forms, &w, &first);
            for (l, c) in (from..columns).take(L).enumerate() {
                (out[c], out[columns + c]) = if lit(row, c) { (z[l] as f32, worse(row, c) / sure[l].clamp(1.0, 1.0 / LEAST) as f32) } else { (0.0, UNKNOWN) };
            }
        }
    });
    let best = learn::<1>(&plane, &steep, common, radius);
    let mut out = vec![DARK; pixels];
    each(out.chunks_mut(columns).enumerate(), |(row, out)| for (c, out) in out.iter_mut().enumerate().filter(|&(c, _)| lit(row, c)) {
        let ([x, y, across], [z, up]) = ([0, 1, 2].map(|k: usize| plane.line(row, k)[c]), [0, 1].map(|k: usize| best.line(row, k)[c]));
        let h = (x * x + y * y).max(1e-12);
        let n = h + z * z;
        // `x` is not negative. Directions below 0 are turned around, unless they are so close to it that they would end at pi.
        let direction = y.atan2(x);
        let (flip, direction) = if direction < 0.0 && direction + PI < PI { (-1.0, direction + PI) } else { (1.0, direction.max(0.0)) };
        let slope = (h * up + z * z * across) / (n * n);
        *out = Fibre {
            direction, inclination: (flip * z).atan2(h.sqrt()), thickness: n,
            direction_error: (across / h).sqrt(), inclination_error: slope.sqrt(), thickness_error: 2.0 * (h * across + z * z * up).sqrt(),
            axis_error: (across / n + slope).sqrt(), deviation: alone.line(row, 4)[c], pixels: steep.line(row, 1)[c] / up,
        };
    });
    out
}

/// The part in the plane whose square is the delay `a + i b`: one of the two roots, that with a positive first part.
#[inline(always)]
fn root(a: f32, b: f32) -> [f32; 2] {
    let large = ((a.hypot(b) + a.abs()) / 2.0).sqrt();
    let small = if large > 0.0 { b.abs() / (2.0 * large) } else { 0.0 };
    let (x, y) = if a < 0.0 { (small, large) } else { (large, small) };
    [x, if b < 0.0 { -y } else { y }]
}

wide! {
/// Variance of the part in the plane from the noise of eight pixels, and how much farther than that their views are from any
/// single fibre: 1 if only noise keeps them from it.
fn plain [] [] (forms: &[Form], v: &[Lane; 3], error: &Lane) -> (Lane, Lane) {
    let (mut sure, mut rest) = ([0.0; L], *error);
    for f in forms { for l in 0..L {
        sure[l] += f.a[0][l] + f.a[2][l];
        let (a, b, c, p, q) = (f.a[0][l], f.a[1][l], f.a[2][l], f.b[0][l], f.b[1][l]);
        rest[l] -= f.c[l] - (c * p * p - 2.0 * b * p * q + a * q * q) / (a * c - b * b); // what noise leaves of this view alone
    } }
    let noise = lane(|l| {
        let k = core::f64::consts::FRAC_PI_2;
        2.0 / (sure[l] * (k * (k * (v[0][l] * v[0][l] + v[1][l] * v[1][l])).min(1.4).cos()).powi(2))
    });
    (noise, rest.map(|r| r.max(0.0) / (2 * forms.len() - 3) as f64))
} }

wide! {
/// The part of eight pixels out of the plane that suits all their views best if the part in the plane is `w`, and the
/// inverse of its variance. The signal of the tilts is almost linear in it, so a few Gauss-Newton steps from 0 will do for
/// most. Steep fibres need a second start, from the fit of the pixel alone: `first`.
fn slope [] [] (frames: &[Frame], forms: &[Form], w: &[Lane; 2], first: &Lane) -> (Lane, Lane) {
    let (mut best, mut sure, mut least) = ([0.0; L], [1e-9; L], [f64::INFINITY; L]);
    for start in [&[0.0; L], first] {
        let mut z = lane(|l| start[l].clamp(-1.0, 1.0));
        for _ in 0..6 {
            let (mut error, mut down, mut firm) = ([0.0; L], [0.0; L], [1e-9; L]);
            for (r, f) in frames.iter().zip(forms) {
                let x = lane(|l| r.x[0] * w[0][l] + r.x[1] * w[1][l] + r.x[2] * z[l]);
                let y = lane(|l| r.y[0] * w[0][l] + r.y[1] * w[1][l] + r.y[2] * z[l]);
                let (s, d) = phase(r.k, &lane(|l| x[l] * x[l] + y[l] * y[l]));
                for l in 0..L {
                    let (p, q) = (x[l] * x[l] - y[l] * y[l], 2.0 * x[l] * y[l]);
                    let h = 2.0 * d[l] * (x[l] * r.x[2] + y[l] * r.y[2]);
                    let (u, v) = (h * p + 2.0 * s[l] * (x[l] * r.x[2] - y[l] * r.y[2]), h * q + 2.0 * s[l] * (y[l] * r.x[2] + x[l] * r.y[2]));
                    let (p, q) = (s[l] * p, s[l] * q);
                    let (a, b) = (f.a[0][l] * p + f.a[1][l] * q - f.b[0][l], f.a[1][l] * p + f.a[2][l] * q - f.b[1][l]);
                    error[l] += p * (a - f.b[0][l]) + q * (b - f.b[1][l]);
                    down[l] += a * u + b * v;
                    firm[l] += u * (f.a[0][l] * u + f.a[1][l] * v) + v * (f.a[1][l] * u + f.a[2][l] * v);
                }
            }
            for l in 0..L {
                if error[l] < least[l] { (least[l], best[l], sure[l]) = (error[l], z[l], firm[l]) }
                z[l] = (z[l] - down[l] / firm[l]).clamp(-1.0, 1.0);
            }
        }
    }
    (best, sure)
} }

/// How much the noise of neighbours has in common: the factor by which the mean over many of them is less sure than that of
/// pixels with noise of their own. Measured on what a sine leaves of every view, for the next pixels and those after them.
fn in_common<T: Copy + Into<f64> + Sync>(images: &[T], waves: &[[f64; 2]], tilts: usize, columns: usize, lit: impl Fn(usize, usize) -> bool + Sync) -> f32 {
    let (n, pixels) = (waves.len(), images.len() / (tilts * waves.len()));
    let rows = pixels / columns;
    if n < 4 { return 1.0 } // three angles leave nothing
    let every = (rows / 64).clamp(1, 4);
    // Sum of products and their number, for pixels 0, 1 and 2 apart.
    let mut sums = vec![[[0.0f64; 2]; 3]; rows.div_ceil(every)];
    each(sums.iter_mut().enumerate(), |(i, sums)| for tilt in 0..tilts {
        let left: Vec<Vec<f64>> = (i * every..rows.min(i * every + 3)).map(|row| {
            let read = |angle: usize, c: usize| -> f64 { images[(tilt * n + angle) * pixels + row * columns + c].into() };
            let mut out = vec![f64::NAN; n * columns];
            for c in (0..columns).filter(|&c| lit(row, c)) {
                let [mean, a, b] = (0..n).fold([0.0; 3], |[m, a, b], k| { let v = read(k, c); [m + v, a + waves[k][0] * v, b + waves[k][1] * v] }).map(|v| v / n as f64);
                for k in 0..n { out[k * columns + c] = (read(k, c) - mean - 2.0 * (a * waves[k][0] + b * waves[k][1])) / mean.sqrt() }
            }
            out
        }).collect();
        for (far, sum) in sums.iter_mut().enumerate() {
            let mut add = |a: &[f64], b: &[f64]| for (a, b) in a.iter().zip(b) { let p = a * b; if !p.is_nan() { *sum = [sum[0] + p, sum[1] + 1.0] } };
            if let Some(below) = left.get(far) { add(&left[0], below) }
            for line in left[0].chunks(columns).filter(|_| far > 0) { add(line, &line[far.min(columns)..]) }
        }
    });
    let mean = [0, 1, 2].map(|k: usize| { let [sum, count] = sums.iter().fold([0.0; 2], |s, v| [s[0] + v[k][0], s[1] + v[k][1]]); if count > 0.0 { sum / count } else { 0.0 } });
    if mean[0] > 0.0 { (1.0 + 2.0 * (mean[1].max(0.0) + mean[2].max(0.0)) / mean[0]).powi(2) as f32 } else { 1.0 }
}

/// Moves every pixel towards what its neighbours predict, as far as that is surer than the pixel. `seen` holds `N` numbers
/// and the variance of their noise, and so does the result. With one number, that is the part out of the plane of a fibre whose
/// part in it is in `plane`.
fn learn<const N: usize>(plane: &Lines, seen: &Lines, common: f32, radius: usize) -> Lines {
    let (columns, pixels) = (seen.columns, seen.of.len() / seen.lines);
    let around = |guess: &Lines, reach: usize, own: bool| Lines::new(N + 1, columns, pixels).fill(|row, out| {
        gather::<N>(plane, seen, guess, row, reach, own, out);
        // A mean that includes the pixel is at least as sure as the pixel.
        for (o, alone) in out[N * columns..].iter_mut().zip(seen.line(row, N)) { *o = (*o * common).min(if own { *alone } else { UNKNOWN }) }
    });
    let mut guess = None;
    let mut reach = 1;
    while reach < radius {
        guess = Some(around(guess.as_ref().unwrap_or(seen), reach, true));
        reach += 1 + reach / 3;
    }
    let near = around(guess.as_ref().unwrap_or(seen), radius, false);
    // The error to expect of a prediction is what the difference to the pixels has left when their noise is taken away.
    let usual = nearby((0..pixels).map(|i| {
        let (row, c) = (i / columns, i % columns);
        let noise = seen.line(row, N)[c] + near.line(row, N)[c];
        let apart = (0..N).map(|k| (seen.line(row, k)[c] - near.line(row, k)[c]).powi(2)).sum::<f32>() / N as f32;
        [apart.min(16.0 * noise) - noise, 0.0, 0.0, if noise < UNKNOWN { 1.0 / (noise * noise).max(1e-24) } else { 0.0 }]
    }).collect(), columns, USUAL);
    Lines::new(N + 1, columns, pixels).fill(|row, out| for c in 0..columns {
        let (noise, doubt) = (seen.line(row, N)[c], near.line(row, N)[c]);
        let prior = usual[row * columns + c][0].max(0.0) + doubt;
        let own = prior / (prior + noise);
        for k in 0..N { out[k * columns + c] = near.line(row, k)[c] + own * (seen.line(row, k)[c] - near.line(row, k)[c]) }
        out[N * columns + c] = own * noise + (1.0 - own).powi(2) * UNSURE * (noise + doubt);
    })
}

wide! {
/// Weighted means of the neighbours of a row, with or without the pixels themselves, and the variance that their noise
/// leaves in them. `guess` is what tells the pixels apart.
fn gather [const N: usize] [N] (plane: &Lines, seen: &Lines, guess: &Lines, row: usize, reach: usize, own: bool, out: &mut [f32]) {
    let (columns, rows, reach) = (seen.columns, seen.of.len() / seen.lines / seen.columns, reach as isize);
    let (mut weight, mut turned) = (vec![0.0f32; columns], vec![0.0f32; columns]);
    let (value, noise) = out.split_at_mut(N * columns);
    for (y, x) in (-reach..=reach).flat_map(|y| (-reach..=reach).map(move |x| (y, x))) {
        if y * y + x * x > reach * (reach + 1) || (!own && (y, x) == (0, 0)) { continue }
        let Some(line) = row.checked_add_signed(y).filter(|&line| line < rows) else { continue };
        let Some(count) = columns.checked_sub(x.unsigned_abs()).filter(|&count| count > 0) else { continue };
        let (here, there) = (x.min(0).unsigned_abs(), x.max(0) as usize);
        // Numbers of the pixels and of their neighbours, for the same places in the slices.
        macro_rules! pair { ($of:expr, $k:expr) => { (&$of.line(row, $k)[here..][..count], &$of.line(line, $k)[there..][..count]) } }
        let known: [_; N] = core::array::from_fn(|k| pair!(guess, k));
        let (doubt, noisy, [across, along, vague]) = (pair!(guess, N), pair!(seen, N).1, [0, 1, 2].map(|k: usize| pair!(plane, k)));
        for (i, ((turned, weight), noise)) in turned[..count].iter_mut().zip(&mut weight[here..][..count]).zip(&mut noise[here..][..count]).enumerate() {
            let noises = doubt.0[i] + doubt.1[i];
            let (mut turn, mut far) = (1.0, 0.0);
            if N == 1 { // v and -v are the same fibre: take the one that is likelier to agree
                let ((a, b), (c, d)) = ((across.0[i], across.1[i]), (along.0[i], along.1[i]));
                let agree = (a * b + c * d) / (vague.0[i] + vague.1[i]) + known[0].0[i] * known[0].1[i] / noises;
                turn = if agree < 0.0 { -1.0 } else { 1.0 };
                far = (turn * b - a).powi(2) + (turn * d - c).powi(2);
            }
            let mut apart = 0.0;
            for (a, b) in &known { apart += (turn * b[i] - a[i]).powi(2) / N as f32 }
            let same = (OTHER * noises / apart).min(1.0);
            let k = same * same * same / (noisy[i] + BLUR * far + (apart - NOISE * noises).max(0.0));
            *turned = k * turn;
            *weight += k;
            *noise += k * (k * noisy[i]);
        }
        for (k, value) in value.chunks_mut(columns).enumerate() {
            for ((o, v), k) in value[here..][..count].iter_mut().zip(pair!(seen, k).1).zip(&turned) { *o += k * v }
        }
    }
    for value in value.chunks_mut(columns) { for (v, w) in value.iter_mut().zip(&weight) { *v = if *w > 0.0 { *v / w } else { 0.0 } } }
    for (n, w) in noise.iter_mut().zip(&weight) { *n = if *w > 0.0 { *n / w / w } else { UNKNOWN } }
} }
