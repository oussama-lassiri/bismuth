//! Fibre orientation and section thickness of every pixel from a flat and several tilted measurements.
//!
//! This minimizes the weighted error of the ROFL method (D. Schmitz et al., Front. Neuroanat. 12:75, 2018,
//! doi:10.3389/fnana.2018.00075) with the same model, noise and weights. Two exact rewritings make it fast:
//!
//! 1. The model is linear in `u = sin(retardation) (cos 2 direction, sin 2 direction)` of each tilt. The weighted error
//!    over all filter angles is therefore a quadratic form in the two numbers `u`. Each tilt is reduced once to six
//!    numbers, whatever the number of angles; the images are not needed again.
//! 2. The unknown is the vector `v = sqrt(thickness) * fibre axis`. In a tilted frame with components `X, Y` of `v`,
//!    `u = s(X² + Y²) (X² - Y², 2XY)` with a smooth function `s`. Nothing is singular for steep fibres, and there are no
//!    bounds: `v` and `-v` are the same fibre.
use super::{lane, Lane, L};
use super::{collect, each, excerpt, CHUNK};
use core::f64::consts::{FRAC_PI_2, PI};

/// How the measurement was made. The first tilt must be the flat one.
#[derive(Clone, Debug)]
pub struct Setup {
    /// Tilt angle inside the tissue and direction of the tilt for every measurement, in radians.
    pub tilts: Vec<(f64, f64)>,
    /// Number of filter angles, evenly spread over half a turn from `offset`.
    pub angles: usize,
    pub offset: f64,
    /// Variance of the camera signal divided by its mean.
    pub gain: f64,
}
impl Setup {
    /// One flat measurement and tilts by `angle` towards 0, 90, 180 and 270 degrees.
    pub fn five(angle: f64, angles: usize, gain: f64) -> Self {
        let mut tilts = vec![(0.0, 0.0)];
        tilts.extend((0..4).map(|q| (angle, q as f64 * FRAC_PI_2)));
        Self { tilts, angles, offset: 0.0, gain }
    }
}

/// Result for one pixel; angles in radians. Errors are one standard deviation, scaled by how well the model fits.
/// All fields are NaN where no light was measured.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fibre {
    /// Angle in the section plane, 0 to pi, and angle out of it, -pi/2 to pi/2.
    pub direction: f32, pub inclination: f32,
    /// Relative section thickness: birefringence times thickness, 1 for a quarter wave.
    pub thickness: f32,
    pub direction_error: f32, pub inclination_error: f32, pub thickness_error: f32,
    /// Error of the axis as an angle in space. Unlike the direction error it stays meaningful for steep fibres.
    pub axis_error: f32,
    /// Weighted sum of squared deviations, per pixel that took part.
    pub deviation: f32,
    /// Number of pixels that took part: 1 for a pixel on its own.
    pub pixels: f32,
}
pub(super) const DARK: Fibre = Fibre {
    direction: f32::NAN, inclination: f32::NAN, thickness: f32::NAN, direction_error: f32::NAN, inclination_error: f32::NAN,
    thickness_error: f32::NAN, axis_error: f32::NAN, deviation: f32::NAN, pixels: 0.0,
};

/// `v` is kept below this squared length. The thickness is unique only up to 1.
const LONGEST: f64 = 2.0;
/// Values of the out-of-plane component tried first, on both sides.
const TRIES: usize = 6;

/// One row pair of the rotation into a tilted frame, and the phase factor of the longer light path there.
pub(super) struct Frame { pub(super) x: [f64; 3], pub(super) y: [f64; 3], pub(super) k: f64 }
fn frame(&(tau, psi): &(f64, f64)) -> Frame {
    let ((st, ct), (s, c)) = (tau.sin_cos(), psi.sin_cos());
    Frame { x: [ct * c * c + s * s, (ct - 1.0) * s * c, c * st], y: [(ct - 1.0) * s * c, ct * s * s + c * c, s * st], k: FRAC_PI_2 / ct }
}

/// Quadratic form of one tilt: `a u·u - 2 b·u + c` with the symmetric matrix `a`.
#[derive(Clone, Copy, Default)]
pub(super) struct Form { pub(super) a: [Lane; 3], pub(super) b: [Lane; 2], pub(super) c: Lane }

/// Fits every pixel. `images` holds one image after the other: all filter angles of the first tilt, then the next tilt.
pub fn fit<T: Copy + Into<f64> + Sync>(setup: &Setup, images: &[T]) -> Vec<Fibre> {
    let (frames, waves, pixels) = prepare(setup, images);
    let mut out = collect(pixels, |_| DARK);
    each(out.chunks_mut(CHUNK / 8).enumerate(), |(c, out)| {
        let (mut forms, mut part) = (vec![Form::default(); frames.len()], Vec::new());
        let apart = excerpt(images, pixels, c * (CHUNK / 8), out.len(), &mut part);
        for (g, out) in out.chunks_mut(L).enumerate() {
            let lit = reduce(&part, apart, g * L, out.len(), &waves, setup.gain, &mut forms);
            let (v, e, m) = solve(&frames, &forms);
            for (l, out) in out.iter_mut().enumerate().filter(|&(l, _)| lit[l]) {
                *out = report(v.map(|v| v[l]), e[l], m.map(|m| m[l]), frames.len() * (waves.len() - 1), 1.0);
            }
        }
    });
    out
}
/// Frames of the tilts, sine and cosine factors of the filter angles, and number of pixels.
pub(super) fn prepare<T>(setup: &Setup, images: &[T]) -> (Vec<Frame>, Vec<[f64; 2]>, usize) {
    let (tilts, angles) = (setup.tilts.len(), setup.angles);
    assert!((2..=16).contains(&tilts) && setup.tilts[0].0 == 0.0 && setup.tilts.iter().all(|t| t.0.abs() < 1.0 && t.1.is_finite()), "bismuth::pli: a flat measurement first, then 1 to 15 tilted by less than 1 radian needed");
    assert!((3..=100_000).contains(&angles) && setup.gain > 0.0 && setup.gain < f64::INFINITY && setup.offset.is_finite(), "bismuth::pli: 3 to 100000 angles and a positive gain needed");
    assert_eq!(images.len() % (tilts * angles), 0, "bismuth::pli: images must hold tilts * angles images of equal size");
    let waves = (0..angles).map(|i| 2.0 * (PI * i as f64 / angles as f64 + setup.offset)).map(|a| [a.sin(), -a.cos()]).collect();
    (setup.tilts.iter().map(frame).collect(), waves, images.len() / (tilts * angles))
}

/// Fits every pixel together with those neighbours up to `radius` pixels away that show the same fibre.
/// `images` must show a single section with rows of `columns` pixels: all rows count as neighbours of the next.
///
/// A neighbour takes part if the pixel's fibre explains the neighbour's own measurements nearly as well as the
/// neighbour's own best fit does: if its error rises by less than `limit` (times 1 + 1 / pixels behind the fibre so far).
/// For equal fibres with independent noise that rise follows a chi-squared distribution with 3 degrees of freedom, and 7.8
/// would keep 95% of them. In tissue hardly any two fibres are equal. With 20, neighbours whose fibres differ a little
/// take part as well, and in our tests that error is smaller than the noise they remove.
/// The radius grows from 1 to `radius`, and every round tests all neighbours again. From fibres 20 degrees apart on, the
/// fits found so far must agree as well, with a limit of 7.8 at most: they rest on more pixels and show differences that
/// hide in the noise of one.
///
/// Because the quadratic forms of the tilts simply add up, the result is the exact fit to all measurements of the pixels
/// that take part, not an average of images or angles. Borders between wide fibre bundles stay sharp. A structure thinner
/// than about five pixels can still vanish, with small error bars, if it differs from its surroundings only in slope. A
/// small `radius` is safer for these. The error bars are too small where the fibres of neighbours differ by less than the
/// test notices. The idea of growing neighbourhoods with a test is
/// known as propagation-separation (J. Polzehl and V. Spokoiny, Probab. Theory Relat. Fields 135, 2006).
pub fn fit_together<T: Copy + Into<f64> + Sync>(setup: &Setup, images: &[T], columns: usize, radius: usize, limit: f64) -> Vec<Fibre> {
    let (frames, waves, pixels) = prepare(setup, images);
    assert!(columns > 0 && pixels % columns == 0, "bismuth::pli: the images must consist of full rows");
    assert!(radius <= 50 && !limit.is_nan(), "bismuth::pli: a radius of up to 50 and a limit needed");
    let tilts = frames.len();
    let mut now = collect(pixels, |_| Known { v: [0.0; 3], sure: [0.0; 6], error: f32::NAN, pixels: 0.0 });
    // The forms of all pixels of a row, one number after the other: 6 for every tilt.
    let mut stored = vec![0.0f32; pixels * tilts * 6];
    each(stored.chunks_mut(columns * tilts * 6).zip(now.chunks_mut(columns)).enumerate(), |(row, (stored, now))| {
        let (mut forms, mut part) = (vec![Form::default(); tilts], Vec::new());
        let apart = excerpt(images, pixels, row * columns, columns, &mut part);
        for (g, now) in now.chunks_mut(L).enumerate() {
            let lit = reduce(&part, apart, g * L, now.len(), &waves, setup.gain, &mut forms);
            let (v, e, m) = solve(&frames, &forms);
            for (l, now) in now.iter_mut().enumerate().filter(|&(l, _)| lit[l]) { *now = Known { v: v.map(|v| v[l] as f32), sure: m.map(|m| m[l] as f32), error: e[l] as f32, pixels: 1.0 } }
            for (t, f) in forms.iter().enumerate() {
                for (k, part) in [&f.a[0], &f.a[1], &f.a[2], &f.b[0], &f.b[1], &f.c].iter().enumerate() {
                    for l in 0..now.len() { stored[(t * 6 + k) * columns + g * L + l] = part[l] as f32 }
                }
            }
        }
    });
    let alone = collect(pixels, |i| now[i].error);
    let mut out = collect(pixels, |_| DARK);
    for round in 1.min(radius)..=radius {
        let reach = round as isize;
        let near: Vec<(isize, isize)> = (-reach..=reach).flat_map(|y| (-reach..=reach).map(move |x| (y, x))).filter(|&(y, x)| y * y + x * x <= reach * (reach + 1)).collect();
        let mut next = collect(pixels, |i| now[i]);
        each(next.chunks_mut(columns).zip(out.chunks_mut(columns)).enumerate(), |(row, (next, out))| {
            let mut sums = vec![Form::default(); tilts];
            for (g, (next, out)) in next.chunks_mut(L).zip(out.chunks_mut(L)).enumerate() {
                let count = gather(&frames, &stored, &alone, &now, columns, [row, g * L], &near, limit, &mut sums);
                let (v, e, m) = solve(&frames, &sums);
                for (l, (next, out)) in next.iter_mut().zip(out).enumerate().filter(|&(l, _)| count[l] > 0.0) {
                    *next = Known { v: v.map(|v| v[l] as f32), sure: m.map(|m| (m[l] / count[l]) as f32), error: 0.0, pixels: count[l] as f32 };
                    *out = report(v.map(|v| v[l]), e[l], m.map(|m| m[l]), tilts * (setup.angles - 1), count[l]);
                }
            }
        });
        now = next;
    }
    out
}
/// What is known about a pixel so far: its fibre, how firmly one of the pixels behind it holds it (their mean Gauss-Newton
/// matrix), the error of its own best fit and how many pixels took part.
#[derive(Clone, Copy)]
struct Known { v: [f32; 3], sure: [f32; 6], error: f32, pixels: f32 }
/// Fibres closer than this may be one, for the test that compares two fits: cos² of 20 degrees.
const CLOSE: f32 = 0.883_022_2;
/// The largest limit of that test. Equal fibres pass 95 times in 100.
const STRICT: f64 = 7.8;
/// How far the fits of two pixels are apart, on the scale of `limit`. Both rest on more pixels every round, so this finds
/// differences that the noise of a single pixel hides.
#[inline(always)]
fn apart(a: &Known, b: &Known) -> f32 {
    let dot = |a: &[f32; 3], b: &[f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if dot(&a.v, &b.v).powi(2) > CLOSE * dot(&a.v, &a.v) * dot(&b.v, &b.v) { return 0.0 }
    let worse = |m: &[f32; 6], sign: f32| {
        let [x, y, z] = [0, 1, 2].map(|i: usize| a.v[i] - sign * b.v[i]); // v and -v are the same fibre
        m[0] * x * x + m[3] * y * y + m[5] * z * z + 2.0 * (m[1] * x * y + m[2] * x * z + m[4] * y * z)
    };
    let least = worse(&a.sure, 1.0).min(worse(&a.sure, -1.0)).min(worse(&b.sure, 1.0)).min(worse(&b.sure, -1.0));
    least * a.pixels * b.pixels / (a.pixels + b.pixels) / (1.0 + 1.0 / a.pixels.min(b.pixels))
}

wide! {
/// Adds up the forms of all neighbours that agree with the fibres of eight pixels. Returns how many did.
fn gather [] [] (frames: &[Frame], stored: &[f32], alone: &[f32], now: &[Known], columns: usize, at: [usize; 2], near: &[(isize, isize)], limit: f64, sums: &mut [Form]) -> Lane {
    let (row, first, tilts) = (at[0] * columns, at[1], frames.len());
    let own = |l: usize| now.get(row + first + l).filter(|_| first + l < columns);
    let v: [Lane; 3] = [0, 1, 2].map(|i| lane(|l| own(l).map_or(0.0, |n| n.v[i].into())));
    let most = lane(|l| own(l).filter(|n| n.pixels > 0.0).map_or(f64::NEG_INFINITY, |n| limit * (1.0 + 1.0 / f64::from(n.pixels))));
    let mut count = [0.0; L];
    sums.fill(Form::default());
    let (mut forms, mut signals) = ([Form::default(); 16], [[[0.0; L]; 2]; 16]);
    let (forms, signals) = (&mut forms[..tilts], &mut signals[..tilts]);
    for (s, f) in signals.iter_mut().zip(frames) { *s = expected(f, &v) }
    for &(y, x) in near {
        let Some(line) = at[0].checked_add_signed(y).filter(|&line| line * columns < now.len()) else { continue };
        let from = first as isize + x;
        let inside = from >= 0 && from as usize + L <= columns;
        let load = |values: &[f32], other: f32| -> Lane {
            if inside { values[from as usize..][..L].first_chunk::<L>().unwrap().map(f64::from) }
            else { lane(|l| values.get((from + l as isize) as usize).map_or(other, |&v| v).into()) }
        };
        let base = &stored[line * columns * tilts * 6..][..columns * tilts * 6];
        for (t, f) in forms.iter_mut().enumerate() {
            let part = |k: usize| load(&base[(t * 6 + k) * columns..][..columns], 0.0);
            *f = Form { a: [part(0), part(1), part(2)], b: [part(3), part(4)], c: part(5) };
        }
        let best = load(&alone[line * columns..][..columns], f32::NAN);
        let e = misfit(forms, signals);
        // A pixel always takes part in its own fit. Dark neighbours have no error (NaN) and never do.
        let most = if (y, x) == (0, 0) { lane(|l| if most[l] > f64::NEG_INFINITY { f64::INFINITY } else { most[l] }) } else { most };
        let other = |l: usize| usize::try_from(from + l as isize).ok().filter(|&c| c < columns).map(|c| &now[line * columns + c]);
        let far = lane(|l| match (own(l), other(l)) { (Some(a), Some(b)) => apart(a, b).into(), _ => 0.0 });
        let on = lane(|l| if e[l] - best[l] < most[l] && !(far[l] > limit.clamp(0.0, STRICT)) { 1.0 } else { 0.0 });
        for (s, f) in sums.iter_mut().zip(&*forms) {
            for (s, f) in s.a.iter_mut().zip(&f.a) { for l in 0..L { s[l] += on[l] * f[l] } }
            for (s, f) in s.b.iter_mut().zip(&f.b) { for l in 0..L { s[l] += on[l] * f[l] } }
            for l in 0..L { s.c[l] += on[l] * f.c[l] }
        }
        for l in 0..L { count[l] += on[l] }
    }
    count
} }

wide! {
/// Reduces the images of eight pixels (fewer at the end) to one form per tilt. Tells which pixels have light in every tilt.
pub(super) fn reduce [T: Copy + Into<f64>] [T] (images: &[T], pixels: usize, first: usize, count: usize, waves: &[[f64; 2]], gain: f64, forms: &mut [Form]) -> [bool; L] {
    let (n, mut lit) = (waves.len(), [true; L]);
    let read = |image: usize| -> Lane {
        let at = &images[image * pixels + first..][..count];
        match at.first_chunk::<L>() { Some(at) => at.map(|v| v.into()), None => lane(|l| at.get(l).map_or(1.0, |&v| v.into())) }
    };
    for (t, form) in forms.iter_mut().enumerate() {
        let mut mean = [0.0; L];
        for i in 0..n { let v = read(t * n + i); for l in 0..L { mean[l] += v[l] } }
        for l in 0..L { mean[l] /= n as f64; lit[l] &= mean[l] > 0.0 && mean[l] < f64::INFINITY; if !lit[l] { mean[l] = 1.0 } }
        let mut f = Form::default();
        for (i, w) in waves.iter().enumerate() {
            let v = read(t * n + i);
            for l in 0..L {
                // A pixel without light must leave finite numbers too: its neighbours multiply them by zero.
                let v = if lit[l] { v } else { [1.0; L] };
                // Relative signal y = v / mean - 1 with variance gain (v / mean² + v² / (mean³ n)). Dark noise cannot make
                // the weight infinite: signals below a thousandth of the mean count as that.
                let q = v[l] / mean[l];
                let r = if q > 1e-3 { q } else { 1e-3 };
                let weight = mean[l] / (gain * r * (1.0 + r / n as f64));
                let y = q - 1.0;
                f.a[0][l] += weight * w[0] * w[0];
                f.a[1][l] += weight * w[0] * w[1];
                f.a[2][l] += weight * w[1] * w[1];
                f.b[0][l] += weight * w[0] * y;
                f.b[1][l] += weight * w[1] * y;
                f.c[l] += weight * y * y;
            }
        }
        *form = f;
    }
    lit
} }

/// `s = sin(k h) / h` and its derivative by `h`, from the series, which is accurate to 1e-9 up to `h` = [`LONGEST`].
#[inline(always)]
pub(super) fn phase(k: f64, h: &Lane) -> (Lane, Lane) {
    let (mut s, mut d) = ([0.0; L], [0.0; L]);
    for n in (0..12).rev() {
        for l in 0..L {
            let z = k * h[l] * (k * h[l]);
            d[l] = d[l] * z + s[l];
            s[l] = s[l] * z + SERIES[n];
        }
    }
    (lane(|l| k * s[l]), lane(|l| 2.0 * k * k * k * h[l] * d[l]))
}
/// Coefficients of sin(x) / x in powers of x².
const SERIES: [f64; 12] = {
    let (mut c, mut n) = ([1.0; 12], 1);
    while n < 12 { c[n] = -c[n - 1] / ((2 * n) as f64 * (2 * n + 1) as f64); n += 1 }
    c
};

/// Error at `v`, its gradient and the Gauss-Newton matrix (order 00, 01, 02, 11, 12, 22), both halved.
#[inline(always)]
fn slope(frames: &[Frame], forms: &[Form], v: &[Lane; 3]) -> (Lane, [Lane; 3], [Lane; 6]) {
    let (mut e, mut g, mut m) = ([0.0; L], [[0.0; L]; 3], [[0.0; L]; 6]);
    for (r, f) in frames.iter().zip(forms) {
        let x = lane(|l| r.x[0] * v[0][l] + r.x[1] * v[1][l] + r.x[2] * v[2][l]);
        let y = lane(|l| r.y[0] * v[0][l] + r.y[1] * v[1][l] + r.y[2] * v[2][l]);
        let (s, d) = phase(r.k, &lane(|l| x[l] * x[l] + y[l] * y[l]));
        for l in 0..L {
            let (p, q) = (x[l] * x[l] - y[l] * y[l], 2.0 * x[l] * y[l]);
            let u = [s[l] * p, s[l] * q];
            let au = [f.a[0][l] * u[0] + f.a[1][l] * u[1], f.a[1][l] * u[0] + f.a[2][l] * u[1]];
            e[l] += u[0] * (au[0] - 2.0 * f.b[0][l]) + u[1] * (au[1] - 2.0 * f.b[1][l]) + f.c[l];
            let (dx, dy) = (2.0 * d[l] * x[l], 2.0 * d[l] * y[l]);
            let ux = [dx * p + 2.0 * s[l] * x[l], dx * q + 2.0 * s[l] * y[l]];
            let uy = [dy * p - 2.0 * s[l] * y[l], dy * q + 2.0 * s[l] * x[l]];
            let mut j = [[0.0; 2]; 3];
            for i in 0..3 { for c in 0..2 { j[i][c] = ux[c] * r.x[i] + uy[c] * r.y[i] } }
            let miss = [au[0] - f.b[0][l], au[1] - f.b[1][l]];
            let aj = [0, 1, 2].map(|i: usize| [f.a[0][l] * j[i][0] + f.a[1][l] * j[i][1], f.a[1][l] * j[i][0] + f.a[2][l] * j[i][1]]);
            for i in 0..3 { g[i][l] += j[i][0] * miss[0] + j[i][1] * miss[1] }
            for (k, &(a, b)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].iter().enumerate() {
                m[k][l] += j[a][0] * aj[b][0] + j[a][1] * aj[b][1];
            }
        }
    }
    (e, g, m)
}

/// The signal `u` that a tilt should show for `v`.
#[inline(always)]
fn expected(r: &Frame, v: &[Lane; 3]) -> [Lane; 2] {
    let x = lane(|l| r.x[0] * v[0][l] + r.x[1] * v[1][l] + r.x[2] * v[2][l]);
    let y = lane(|l| r.y[0] * v[0][l] + r.y[1] * v[1][l] + r.y[2] * v[2][l]);
    let (s, _) = phase(r.k, &lane(|l| x[l] * x[l] + y[l] * y[l]));
    [lane(|l| s[l] * (x[l] * x[l] - y[l] * y[l])), lane(|l| s[l] * 2.0 * x[l] * y[l])]
}
/// Error of these signals.
#[inline(always)]
fn misfit(forms: &[Form], signals: &[[Lane; 2]]) -> Lane {
    let mut e = [0.0; L];
    for (u, f) in signals.iter().zip(forms) { for l in 0..L {
        e[l] += u[0][l] * (f.a[0][l] * u[0][l] + 2.0 * (f.a[1][l] * u[1][l] - f.b[0][l])) + u[1][l] * (f.a[2][l] * u[1][l] - 2.0 * f.b[1][l]) + f.c[l];
    } }
    e
}
/// Error at `v` alone.
#[inline(always)]
fn error(frames: &[Frame], forms: &[Form], v: &[Lane; 3]) -> Lane {
    let mut e = [0.0; L];
    for (r, f) in frames.iter().zip(forms) { let part = misfit(&[*f], &[expected(r, v)]); for l in 0..L { e[l] += part[l] } }
    e
}

/// Keeps `v` within its largest length.
#[inline(always)]
fn shorten(v: &mut [Lane; 3]) {
    for l in 0..L {
        let n = v[0][l] * v[0][l] + v[1][l] * v[1][l] + v[2][l] * v[2][l];
        let f = if n > LONGEST { (LONGEST / n).sqrt() } else { 1.0 };
        for v in v.iter_mut() { v[l] *= f }
    }
}

wide! {
/// Best `v` of eight pixels, the error there and the Gauss-Newton matrix.
pub(super) fn solve [] [] (frames: &[Frame], forms: &[Form]) -> ([Lane; 3], Lane, [Lane; 6]) {
    // The first tilt gives u = sin(k h) (cos 2 direction, sin 2 direction) with h = X² + Y², so X and Y are known up to noise.
    let f = &forms[0];
    let det = lane(|l| f.a[0][l] * f.a[2][l] - f.a[1][l] * f.a[1][l]);
    let u = [lane(|l| (f.a[2][l] * f.b[0][l] - f.a[1][l] * f.b[1][l]) / det[l]), lane(|l| (f.a[0][l] * f.b[1][l] - f.a[1][l] * f.b[0][l]) / det[l])];
    let mut flat = [[0.0; L]; 2];
    for l in 0..L {
        let r = (u[0][l] * u[0][l] + u[1][l] * u[1][l]).sqrt();
        let c = if r > 1e-12 { u[0][l] / r } else { 1.0 };
        // arcsin(r) / k, from an approximation good to 1%, which is plenty for a start
        let r = if r < 1.0 { r } else { 1.0 };
        let h = 1.0 - (1.0 - r).sqrt() * (1.0 - r * (0.136 - 0.047 * r));
        let (x, y) = (((1.0 + c) * 0.5).max(0.0).sqrt(), ((1.0 - c) * 0.5).max(0.0).sqrt());
        flat[0][l] = x * h.max(1e-4).sqrt();
        flat[1][l] = (if u[1][l] < 0.0 { -y } else { y }) * h.max(1e-4).sqrt();
    }
    // Only the component out of the plane is open: try values on both sides, up to a thickness of 1.
    let room = lane(|l| (1.0 - flat[0][l] * flat[0][l] - flat[1][l] * flat[1][l]).max(0.04).sqrt());
    let (mut best, mut start) = ([[f64::INFINITY; L]; 2], [[0.0; L]; 2]);
    for i in 0..TRIES { for side in 0..2 {
        let z = lane(|l| room[l] * (i as f64 + 0.5) / TRIES as f64 * if side == 0 { 1.0 } else { -1.0 });
        let e = error(frames, forms, &[flat[0], flat[1], z]);
        for l in 0..L { if e[l] < best[side][l] { best[side][l] = e[l]; start[side][l] = z[l] } }
    } }
    // Both sides can have a minimum of their own. Descend on both and keep the better one.
    let (v, e, m) = descend(frames, forms, [flat[0], flat[1], start[0]]);
    let (w, d, n) = descend(frames, forms, [flat[0], flat[1], start[1]]);
    let pick = |a: &Lane, b: &Lane| lane(|l| if d[l] < e[l] { b[l] } else { a[l] });
    ([0, 1, 2].map(|i| pick(&v[i], &w[i])), pick(&e, &d), [0, 1, 2, 3, 4, 5].map(|i| pick(&m[i], &n[i])))
} }

/// Levenberg-Marquardt steps on eight pixels at once, until none of them gains a millionth of its error any more.
#[inline(always)]
fn descend(frames: &[Frame], forms: &[Form], mut v: [Lane; 3]) -> ([Lane; 3], Lane, [Lane; 6]) {
    shorten(&mut v);
    let (mut e, mut g, mut m) = slope(frames, forms, &v);
    let (mut damp, mut active) = ([1e-3; L], [1.0; L]);
    for _ in 0..40 {
        let mut next = v;
        for l in 0..L {
            let t = damp[l];
            let floor = 1e-12 * (m[0][l] + m[3][l] + m[5][l]) + 1e-300;
            let [a, d, f] = [0, 3, 5].map(|k: usize| m[k][l] * (1.0 + t) + floor);
            let [b, c, h] = [m[1][l], m[2][l], m[4][l]];
            let cof = [d * f - h * h, c * h - b * f, b * h - c * d, a * f - c * c, b * c - a * h, a * d - b * b];
            let s = active[l] / (a * cof[0] + b * cof[1] + c * cof[2]);
            let r = [g[0][l], g[1][l], g[2][l]];
            next[0][l] -= s * (cof[0] * r[0] + cof[1] * r[1] + cof[2] * r[2]);
            next[1][l] -= s * (cof[1] * r[0] + cof[3] * r[1] + cof[4] * r[2]);
            next[2][l] -= s * (cof[2] * r[0] + cof[4] * r[1] + cof[5] * r[2]);
        }
        shorten(&mut next);
        let (e2, g2, m2) = slope(frames, forms, &next);
        let mut going = 0.0;
        for l in 0..L {
            let good = e2[l] <= e[l];
            let gain = e[l] - e2[l];
            // A tiny gain ends the search. A step uphill is taken back and tried again, shorter, until it is tiny itself.
            let done = (good && gain <= 1e-9 * (e[l] + 1.0)) || (!good && damp[l] > 1e8);
            damp[l] = if good { damp[l] * 0.1 } else { damp[l] * 10.0 };
            if good && active[l] > 0.0 {
                for i in 0..3 { v[i][l] = next[i][l]; g[i][l] = g2[i][l] }
                for i in 0..6 { m[i][l] = m2[i][l] }
                e[l] = e2[l];
            }
            if done { active[l] = 0.0 }
            going += active[l];
        }
        if going == 0.0 { break }
    }
    (v, e, m)
}

/// Turns `v` into angles and the inverse of the Gauss-Newton matrix into their errors. `free` is the number of images per
/// pixel less one for every tilt, because the mean of each tilt is taken from its own images.
fn report(v: [f64; 3], deviation: f64, m: [f64; 6], free: usize, pixels: f64) -> Fibre {
    if !deviation.is_finite() { return DARK }
    let deviation = deviation.max(0.0);
    let flip = if v[1] < 0.0 || (v[1] == 0.0 && v[0] < 0.0) { -1.0 } else { 1.0 };
    let [x, y, z] = v.map(|v| v * flip);
    let (h, n) = (x * x + y * y, x * x + y * y + z * z);
    let across = h.sqrt();
    let [a, b, c, d, f, g] = m;
    let cof = [d * g - f * f, c * f - b * g, b * f - c * d, a * g - c * c, b * c - a * f, a * d - b * b];
    let scale = deviation / (free as f64 * pixels - 3.0) / (a * cof[0] + b * cof[1] + c * cof[2]);
    let product = |p: [f64; 3], q: [f64; 3]| scale * (p[0] * (cof[0] * q[0] + cof[1] * q[1] + cof[2] * q[2])
        + p[1] * (cof[1] * q[0] + cof[3] * q[1] + cof[4] * q[2]) + p[2] * (cof[2] * q[0] + cof[4] * q[1] + cof[5] * q[2]));
    // Derivatives of direction = atan2(y, x), inclination = atan2(z, across) and thickness = n.
    let (by_direction, by_inclination) = ([-y / h, x / h, 0.0], [-x * z / (across * n), -y * z / (across * n), across / n]);
    // Just below pi, f32 rounds up to it. The same axis then has the direction 0 and the opposite slope.
    let direction = y.atan2(x) as f32;
    let (direction, slope) = if f64::from(direction) >= PI { (0.0, -z) } else { (direction, z) };
    let [vd, vi, vt] = [by_direction, by_inclination, [2.0 * x, 2.0 * y, 2.0 * z]].map(|d| product(d, d));
    Fibre {
        direction, inclination: slope.atan2(across) as f32, thickness: n as f32,
        direction_error: vd.sqrt() as f32, inclination_error: vi.sqrt() as f32, thickness_error: vt.sqrt() as f32,
        axis_error: (vd * h / n + vi).sqrt() as f32, deviation: (deviation / pixels) as f32, pixels: pixels as f32,
    }
}

#[test]
fn a_direction_rounded_to_pi_changes_no_error() {
    // Two axes almost the same, of which only the first needs the rounding.
    let [near, beyond] = [1e-9, 1e-7].map(|y| report([-0.5, y, 0.3], 1.0, [2.0, 0.3, 0.5, 3.0, 0.4, 1.5], 40, 1.0));
    assert!(near.direction == 0.0 && beyond.direction > 3.0 && near.inclination == -beyond.inclination, "{near:?} {beyond:?}");
    let errors = |f: Fibre| [f.direction_error, f.inclination_error, f.thickness_error, f.axis_error];
    for (a, b) in errors(near).into_iter().zip(errors(beyond)) { assert!((a / b - 1.0).abs() < 1e-5, "{near:?} {beyond:?}") }
}
