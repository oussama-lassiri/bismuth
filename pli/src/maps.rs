//! Images from orientations: transmittance, direction and retardation from the rotating filter, orientation colours, unit
//! vectors, orientation histograms and affine transformations. Conventions are those of fastPLI (F. Matuschke et al.,
//! J. Open Source Softw. 6:3042, 2021, doi:10.21105/joss.03042), so results can be compared.
use super::{lane, load, math::{atan2, sin_cos_f32}, settle, Lane, L};
use super::each;
use core::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Mutex;

const PART: usize = 1 << 13;

/// Twice the mean light, the direction (0 to pi) and the retardation of every pixel, from images at `angles` filter
/// angles spread evenly over half a turn from `offset`. `images` holds one whole image after the other.
pub fn modalities(images: &[f32], angles: usize, offset: f64, transmittance: &mut [f32], direction: &mut [f32], retardation: &mut [f32]) {
    let n = transmittance.len();
    assert!(angles > 2 && images.len() == angles * n && direction.len() == n && retardation.len() == n, "bismuth::pli: at least 3 images and results of the same size needed");
    for out in [&mut *transmittance, direction, retardation] { settle(out) }
    let waves: Vec<[f64; 2]> = (0..angles).map(|a| (2.0 * (offset + PI * a as f64 / angles as f64)).sin_cos()).map(|(s, c)| [s, c]).collect();
    each(transmittance.chunks_mut(PART).zip(direction.chunks_mut(PART)).zip(retardation.chunks_mut(PART)).enumerate(), |(i, ((t, d), r))| {
        for (k, ((t, d), r)) in t.chunks_mut(1024).zip(d.chunks_mut(1024)).zip(r.chunks_mut(1024)).enumerate() { fourier(images, n, i * PART + k * 1024, &waves, t, d, r) }
    });
}
wide! {
fn fourier [] [] (images: &[f32], pixels: usize, first: usize, waves: &[[f64; 2]], t: &mut [f32], d: &mut [f32], r: &mut [f32]) {
    let mut sums = [[[0.0; L]; 3]; 1024 / L];
    for (a, &[sin, cos]) in waves.iter().enumerate() {
        for (sums, v) in sums.iter_mut().zip(images[a * pixels + first..][..t.len()].chunks(L)) {
            let v = load(v);
            for l in 0..L { sums[0][l] += v[l]; sums[1][l] += v[l] * sin; sums[2][l] += v[l] * cos }
        }
    }
    let n = waves.len() as f64;
    for ((([mean, sin, cos], t), d), r) in sums.iter().zip(t.chunks_mut(L)).zip(d.chunks_mut(L)).zip(r.chunks_mut(L)) {
        let angle = atan2(&lane(|l| -cos[l]), sin);
        let size = lane(|l| 2.0 * (sin[l] * sin[l] + cos[l] * cos[l]).sqrt() / if mean[l] > 1e-5 * n { mean[l] } else { n });
        for (l, ((t, d), r)) in t.iter_mut().zip(d).zip(r).enumerate() {
            let half = (if angle[l] < 0.0 { 0.5 * angle[l] + PI } else { 0.5 * angle[l] }) as f32;
            *t = (2.0 * mean[l] / n) as f32;
            *d = if f64::from(half) >= PI { 0.0 } else { half }; // NaN stays NaN
            *r = size[l] as f32;
        }
    }
} }

/// How an orientation becomes a colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colours {
    /// The hue shows the direction; steep fibres are dark.
    HueBlack,
    /// Red, green and blue show the parts along x, y and z.
    Axes,
}
/// Colours of the orientations, three bytes for each; black where `mask` is 0.
pub fn colours(direction: &[f32], inclination: &[f32], mask: Option<&[u8]>, kind: Colours, out: &mut [u8]) {
    let n = direction.len();
    assert!(inclination.len() == n && out.len() == 3 * n && mask.is_none_or(|m| m.len() == n), "bismuth::pli: images of equal size needed");
    settle(out);
    each(out.chunks_mut(3 * PART).enumerate(), |(i, out)| {
        let at = i * PART..i * PART + out.len() / 3;
        paint(&direction[at.clone()], &inclination[at.clone()], kind, out);
        if let Some(mask) = mask { for (out, &m) in out.chunks_mut(3).zip(&mask[at]) { if m == 0 { out.fill(0) } } }
    });
}
wide! {
fn paint [] [] (direction: &[f32], inclination: &[f32], kind: Colours, out: &mut [u8]) {
    if kind == Colours::Axes {
        for ((out, d), i) in out.chunks_mut(6 * L).zip(direction.chunks(2 * L)).zip(inclination.chunks(2 * L)) {
            let v = axis(d, i).map(|v| v.map(|v| (v.abs() * 255.0 + 1e-5) as u8));
            for (l, out) in out.chunks_mut(3).enumerate() { for (out, v) in out.iter_mut().zip(&v) { *out = v[l] } }
        }
        return;
    }
    for ((out, d), i) in out.chunks_mut(3 * L).zip(direction.chunks(L)).zip(inclination.chunks(L)) {
        let (d, i) = (load(d), load(i));
        // Sixths of the colour circle, and the brightness.
        let hue = lane(|l| { let h = d[l].abs() / PI; 6.0 * (h - h.trunc()) });
        let light = lane(|l| { let v = 1.0 - i[l].abs() / FRAC_PI_2; if v > 0.0 { v } else { 0.0 } });
        let ramp = |v: f64| if v < 0.0 { 0.0 } else if v > 1.0 { 1.0 } else { v };
        let rgb: [Lane; 3] = [lane(|l| light[l] * ramp((hue[l] - 3.0).abs() - 1.0)), lane(|l| light[l] * ramp(2.0 - (hue[l] - 2.0).abs())), lane(|l| light[l] * ramp(2.0 - (hue[l] - 4.0).abs()))];
        // The tiny addition keeps whole numbers from being cut to the one below.
        for (l, out) in out.chunks_mut(3).enumerate() { for (out, v) in out.iter_mut().zip(&rgb) { *out = (v[l] * 255.0 + 1e-9) as u8 } }
    }
} }
/// Unit vectors of up to 16 orientations.
#[inline(always)]
fn axis(direction: &[f32], inclination: &[f32]) -> [[f32; 2 * L]; 3] {
    let load = |v: &[f32]| v.first_chunk().copied().unwrap_or_else(|| { let mut all = [0.0; 2 * L]; all[..v.len()].copy_from_slice(v); all });
    let ((sd, cd), (z, flat)) = (sin_cos_f32(&load(direction)), sin_cos_f32(&load(inclination)));
    [core::array::from_fn(|l| flat[l] * cd[l]), core::array::from_fn(|l| flat[l] * sd[l]), z]
}
/// Parts of the unit vectors along x, y and z.
pub fn unit_vectors(direction: &[f32], inclination: &[f32], out: [&mut [f32]; 3]) {
    assert!(inclination.len() == direction.len() && out.iter().all(|o| o.len() == direction.len()), "bismuth::pli: images of equal size needed");
    let [x, y, z] = out;
    for out in [&mut *x, y, z] { settle(out) }
    let all = x.chunks_mut(PART).zip(y.chunks_mut(PART)).zip(z.chunks_mut(PART)).zip(direction.chunks(PART)).zip(inclination.chunks(PART));
    each(all, |((((x, y), z), d), i)| vectors(d, i, x, y, z));
}
wide! {
fn vectors [] [] (direction: &[f32], inclination: &[f32], x: &mut [f32], y: &mut [f32], z: &mut [f32]) {
    for ((((x, y), z), d), i) in x.chunks_mut(2 * L).zip(y.chunks_mut(2 * L)).zip(z.chunks_mut(2 * L)).zip(direction.chunks(2 * L)).zip(inclination.chunks(2 * L)) {
        for (out, v) in [x, y, z].iter_mut().zip(&axis(d, i)) { match out.first_chunk_mut() { Some(out) => *out = *v, None => out.copy_from_slice(&v[..out.len()]) } }
    }
} }

/// Counts the axes in `around` equal steps of the azimuth (0 to 2 pi) and `steep` equal steps of the angle to the normal
/// (0 to pi / 2). An axis has no sign: it is counted where it points up, and an upright one at azimuth 0. Leaves out pixels with `mask` 0 or without values.
pub fn histogram(direction: &[f32], inclination: &[f32], mask: Option<&[u8]>, around: usize, steep: usize) -> Vec<u64> {
    let n = direction.len();
    assert!(inclination.len() == n && around > 0 && steep > 0 && mask.is_none_or(|m| m.len() == n), "bismuth::pli: images of equal size and at least one step needed");
    let total = Mutex::new(vec![0u64; around * steep]);
    let part = n.div_ceil(64).max(1 << 16);
    each(direction.chunks(part).zip(inclination.chunks(part)).enumerate(), |(k, (d, i))| {
        let mut own = vec![0u64; around * steep];
        for (j, (&d, &i)) in d.iter().zip(i).enumerate() {
            if mask.is_some_and(|m| m[k * part + j] == 0) || !(d.is_finite() && i.is_finite()) { continue }
            let (mut azimuth, mut angle) = (f64::from(d), (FRAC_PI_2 - f64::from(i)).rem_euclid(TAU));
            if angle > PI { azimuth += PI; angle = TAU - angle }
            if angle > FRAC_PI_2 { azimuth += PI; angle = PI - angle }
            azimuth = azimuth.rem_euclid(TAU);
            if i.abs() >= FRAC_PI_2 as f32 { azimuth = 0.0; angle = 0.0 }
            if angle == FRAC_PI_2 && azimuth >= PI { azimuth -= PI }
            let bin = |v: f64, end: f64, count: usize| ((v / end * count as f64) as usize).min(count - 1);
            own[bin(azimuth, TAU, around) * steep + bin(angle, FRAC_PI_2, steep)] += 1;
        }
        for (t, o) in total.lock().unwrap().iter_mut().zip(own) { *t += o }
    });
    total.into_inner().unwrap()
}

/// How values between pixels are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Between {
    /// The nearest pixel, at the border the last one.
    Nearest,
    /// Linear in both directions; NaN outside the image.
    Linear,
    /// Cubic convolution (R. Keys, IEEE Trans. Acoust. Speech Signal Process. 29, 1981); NaN outside the image.
    Cubic,
}
/// Moves images of `rows` by `columns` pixels, one after the other. `back` turns a (row, column) of the result, with a 1
/// added, into the place it comes from.
pub fn transform(images: &[f32], rows: usize, columns: usize, back: [[f64; 3]; 2], between: Between, out: &mut [f32]) {
    let n = rows * columns;
    assert!(n > 0 && images.len() % n == 0 && out.len() == images.len(), "bismuth::pli: whole images and a result of the same size needed");
    settle(out);
    each(out.chunks_mut(columns).enumerate(), |(k, out)| {
        let (image, row) = (&images[k / rows * n..][..n], (k % rows) as f64);
        for (c, out) in out.iter_mut().enumerate() {
            let [y, x] = back.map(|m| m[0] * row + m[1] * c as f64 + m[2]);
            if between == Between::Nearest {
                let near = |v: f64, n: usize| v.round_ties_even().max(0.0).min((n - 1) as f64) as usize;
                *out = image[near(y, rows) * columns + near(x, columns)];
                continue;
            }
            let (Some((ys, wy)), Some((xs, wx))) = (weights(y, rows, between), weights(x, columns, between)) else { *out = f32::NAN; continue };
            let count = if between == Between::Linear { 2 } else { 4 };
            // A pixel without a part in the result must not spoil it if it is NaN.
            let line = |y: usize| (0..count).filter(|&j| wx[j] != 0.0).map(|j| wx[j] * f64::from(image[y * columns + xs[j]])).sum::<f64>();
            *out = (0..count).filter(|&i| wy[i] != 0.0).map(|i| wy[i] * line(ys[i])).sum::<f64>() as f32;
        }
    });
}
/// The pixels around `at` and their weights.
#[inline(always)]
fn weights(at: f64, n: usize, between: Between) -> Option<([usize; 4], [f64; 4])> {
    let end = (n - 1) as f64;
    if !(at >= -1e-6 && at <= end + 1e-6) { return None }
    let at = at.max(0.0).min(end);
    let i = (at as usize).min(n.saturating_sub(2));
    let t = at - i as f64;
    if between == Between::Linear || n < 3 { return Some(([i, (i + 1).min(n - 1), i, i], [1.0 - t, t, 0.0, 0.0])) }
    let mut w = [((2.0 - t) * t - 1.0) * t / 2.0, ((3.0 * t - 5.0) * t * t + 2.0) / 2.0, ((4.0 - 3.0 * t) * t + 1.0) * t / 2.0, (t - 1.0) * t * t / 2.0];
    let mut p = [i.wrapping_sub(1), i, i + 1, i + 2];
    // Beyond the border the image goes on as a parabola through the last three pixels.
    if i == 0 { let [a, b, c, d] = w; p = [0, 1, 2, 2]; w = [b + 3.0 * a, c - 3.0 * a, d + a, 0.0] }
    if i + 2 == n {
        let [a, b, c, d] = w;
        p = [i - 1, i, i + 1, i];
        w = [a + d, b - 3.0 * d, c + 3.0 * d, 0.0];
    }
    Some((p, w))
}
