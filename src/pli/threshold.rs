//! Bootstrapped thresholds between strongly and weakly myelinated tissue, and the probability map made from them.
//!
//! Method and rules for the thresholds: PLImig by J. A. Reuter and M. Menzel et al., Sci. Rep. 12:4328 (2022),
//! doi:10.1038/s41598-022-08140-0. The functions `retardation_threshold`, `transmittance_threshold`, `peaks`, `curvature`
//! and `peak_width` follow its source code, Copyright (c) 2021 Forschungszentrum Jülich / Jan André Reuter, under the MIT
//! License in LICENSE-PLImig.txt.
//!
//! PLImig draws a quarter of all pixels at random, 200 times, and makes histograms of every draw. A threshold depends on
//! a draw only through these histograms. Drawing pixels and counting them is the same as drawing the counts themselves,
//! so here the image is read once, into a histogram of 65536 fine bins, and the counts are drawn from it. The work no
//! longer grows with the number of pixels. Bin edges move by at most 1/256 of a bin.
use crate::iterative::each;
use std::sync::Mutex;

const FINE: usize = 1 << 16;
const LEAST: usize = 64;
const MOST: usize = 256;

/// Counts of an image in 65536 bins between its smallest (at least 0) and largest value. `zeros` of the values in the
/// first bin are exactly 0, which marks masked background.
#[derive(Clone, Debug)]
pub struct Counts { pub low: f64, pub high: f64, bins: Vec<u64>, zeros: u64 }
impl Counts {
    /// Reads an image. Values that are not finite are left out.
    pub fn of(image: &[f32]) -> Self {
        let ends = Mutex::new((f32::INFINITY, f32::NEG_INFINITY));
        each(image.chunks(1 << 18), |part| {
            let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in part { if v.is_finite() { low = low.min(v); high = high.max(v) } }
            let mut e = ends.lock().unwrap();
            *e = (e.0.min(low), e.1.max(high));
        });
        let (low, high) = ends.into_inner().unwrap();
        let (low, high) = (f64::from(low.max(0.0)), f64::from(high));
        let mut bins = vec![0; FINE];
        if !(low < high && high < f64::INFINITY) { return Self { low, high: low, bins, zeros: 0 } }
        let scale = (FINE as f64 / (high - low)) as f32;
        let (base, total) = (low as f32, Mutex::new((&mut bins, 0u64)));
        each(image.chunks(image.len().div_ceil(64).max(1 << 18)), |part| {
            let mut own = vec![0u32; FINE];
            for part in part.chunks(1 << 30) {
                let mut zeros = 0;
                for &v in part {
                    if v >= base && v < f32::INFINITY { own[(((v - base) * scale) as usize).min(FINE - 1)] += 1; zeros += u64::from(v == 0.0) }
                }
                let mut total = total.lock().unwrap();
                for (t, o) in total.0.iter_mut().zip(&mut own) { *t += u64::from(core::mem::take(o)) }
                total.1 += zeros;
            }
        });
        let zeros = total.into_inner().unwrap().1;
        Self { low, high, bins, zeros }
    }
    pub fn total(&self) -> u64 { self.bins.iter().sum() }

    /// The counts of `part` times as many pixels drawn at random, each pixel any number of times. Every count is drawn on
    /// its own, so the number of pixels varies by its square root; the thresholds only see relative heights.
    fn draw(&self, part: f64, random: &mut Random) -> Self {
        let zeros = random.poisson(self.zeros as f64 * part);
        let mut bins: Vec<u64> = self.bins.iter().enumerate().map(|(i, &n)| random.poisson((n - if i == 0 { self.zeros } else { 0 }) as f64 * part)).collect();
        bins[0] += zeros;
        let (first, last) = (bins.iter().position(|&n| n > 0), bins.iter().rposition(|&n| n > 0));
        let (Some(first), Some(last)) = (first, last) else { return Self { low: self.low, high: self.low, bins, zeros } };
        // The draw has its own smallest and largest value.
        let width = (self.high - self.low) / FINE as f64;
        Self { low: self.low + first as f64 * width, high: self.low + (last + 1) as f64 * width, bins: bins[first..=last].to_vec(), zeros }
    }

    /// Histogram of `count` equal bins from `from` to `to`.
    fn histogram(&self, from: f64, to: f64, count: usize) -> Vec<f32> {
        let mut out = vec![0u64; count];
        let (width, scale) = ((self.high - self.low) / self.bins.len() as f64, count as f64 / (to - from));
        for (i, &n) in self.bins.iter().enumerate() {
            let at = (self.low + (i as f64 + 0.5) * width - from) * scale;
            if at >= 0.0 && at <= count as f64 { out[(at as usize).min(count - 1)] += n }
        }
        out.into_iter().map(|n| n as f32).collect()
    }
}

/// Small, fast generator (xoshiro256++, D. Blackman and S. Vigna) with a seed per draw, so results can be repeated.
struct Random([u64; 4]);
impl Random {
    fn new(seed: u64) -> Self {
        let mut s = seed;
        Self(core::array::from_fn(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }))
    }
    /// Uniform in (0, 1).
    fn unit(&mut self) -> f64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        ((out >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }
    /// Number of events with the given mean: products of uniform numbers for small means, else the exact rejection
    /// method PTRS (W. Hörmann, Insurance: Math. Econ. 12, 1993).
    fn poisson(&mut self, mean: f64) -> u64 {
        if mean < 10.0 {
            let (limit, mut p, mut k) = ((-mean).exp(), self.unit(), 0);
            while p > limit { p *= self.unit(); k += 1 }
            return k;
        }
        let (root, log) = (mean.sqrt(), mean.ln());
        let b = 0.931 + 2.53 * root;
        let a = -0.059 + 0.02483 * b;
        let inverse = 1.1239 + 1.1328 / (b - 3.4);
        let edge = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let (u, v) = (self.unit() - 0.5, self.unit());
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + mean + 0.43).floor();
            if us >= 0.07 && v <= edge { return k as u64 }
            if k < 0.0 || (us < 0.013 && v > us) { continue }
            if (v * inverse / (a / (us * us) + b)).ln() <= k * log - mean - ln_factorial(k) { return k as u64 }
        }
    }
}
fn ln_factorial(k: f64) -> f64 {
    if k < 10.0 { return (1..=k as u32).map(|i| f64::from(i).ln()).sum() }
    let x = k + 1.0;
    let i = 1.0 / (x * x);
    (x - 0.5) * x.ln() - x + 0.918_938_533_204_672_7 + (1.0 / 12.0 - i * (1.0 / 360.0 - i / 1260.0)) / x
}

fn normalized(mut h: Vec<f32>) -> Vec<f32> {
    let (low, high) = h.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, u), &v| (l.min(v), u.max(v)));
    let scale = if high > low { 1.0 / (high - low) } else { 0.0 };
    for v in &mut h { *v = (*v - low) * scale }
    h
}
fn highest(h: &[f32], from: usize, to: usize) -> usize {
    let (from, to) = (from.min(h.len() - 1), to.min(h.len()));
    (from..to).fold(from, |m, i| if h[i] > h[m] { i } else { m })
}
fn lowest(h: &[f32], from: usize, to: usize) -> usize { (from..to.min(h.len())).fold(from, |m, i| if h[i] < h[m] { i } else { m }) }

/// Curvature of the histogram seen as a curve; its first peak marks where the slope flattens out.
fn curvature(h: &[f32], low: f32, high: f32) -> Vec<f32> {
    let step = (high - low).abs() / h.len() as f32;
    let mut out = vec![0.0; h.len()];
    for i in 1..h.len() - 1 {
        let d1 = (h[i + 1] - h[i - 1]) / (2.0 * step);
        let d2 = (h[i + 1] - 2.0 * h[i] + h[i - 1]) / (step * step);
        out[i] = d2 / (1.0 + d1 * d1).powf(1.5);
    }
    out
}

/// Peaks between `start` and `stop` that stand out by at least 1% of the largest value there.
fn peaks(h: &[f32], start: i64, stop: i64) -> Vec<usize> {
    let mut found = Vec::new();
    if stop < start { return found }
    let (start, stop) = (start.max(0) as usize, (stop.max(0) as usize).min(h.len()));
    if start >= stop { return found }
    for at in start + 1..stop.saturating_sub(1) {
        if h[at] > h[at - 1] {
            let mut ahead = at + 1;
            while ahead < h.len() && h[ahead] == h[at] { ahead += 1 }
            if ahead < h.len() && h[at] > h[ahead] { found.push((at + ahead - 1) / 2) }
        }
    }
    let top = h[highest(h, start, stop)];
    found.retain(|&p| {
        if h[p] == top { return true }
        let (mut left, mut right) = (h[p], h[p]);
        let mut i = p - 1;
        while i > 0 && h[i] <= h[p] { left = left.min(h[i]); i -= 1 }
        let mut i = p + 1;
        while i < h.len() && h[i] <= h[p] { right = right.min(h[i]); i += 1 }
        (h[p] - left.max(right)) / top >= 0.01
    });
    found
}
fn peak_width(h: &[f32], at: usize) -> usize {
    let half = h[at] * 0.5;
    h[at..].iter().take_while(|&&v| v > half).count()
}

/// Retardation above which tissue counts as strongly myelinated.
pub fn retardation_threshold(counts: &Counts) -> f64 {
    let (low, high) = (counts.low, counts.high);
    // Background set to exactly 0 is not tissue.
    let mut hist = counts.histogram(low, high, MOST);
    hist[0] -= counts.zeros as f32;
    let hist = normalized(hist);
    let first = peaks(&hist, 0, MOST as i64 / 2).last().copied().unwrap_or(0);
    let from = first as f64 * (high - low) / MOST as f64 + low;
    let width = peak_width(&hist[first..], 0);
    let (mut start, mut stop) = (0i64, (LEAST as f64 * 20.0 * width as f64 / MOST as f64).ceil() as i64);
    let (mut bins, mut threshold) = (LEAST, from);
    while bins <= MOST {
        let hist = normalized(counts.histogram(from, high, bins));
        let bent = normalized(curvature(&hist, from as f32, high as f32));
        if let Some(&last) = peaks(&hist, start, stop).last() { start = last as i64 }
        let bin = peaks(&bent, start, stop).first().copied().unwrap_or_else(|| highest(&bent, start as usize, stop as usize));
        threshold = from + bin as f64 * (high - from) / bins as f64;
        start = ((bin as i64 - 2) * 2 - 1).max(0);
        stop = ((bin as i64 + 2) * 2 + 1).min(2 * bins as i64);
        bins *= 2;
    }
    threshold
}

/// Transmittance below which tissue counts as strongly myelinated. `reference` is the mean transmittance of the most
/// strongly myelinated region and `background` that of the glass slide.
///
/// As in PLImig, `reference` and `background` are turned into bins as if the histogram started at 0, although it starts at
/// the smallest value. The threshold therefore depends on the darkest pixel, and a single one can move it a lot. Compare
/// only images with the same smallest value, for example with the background set to 0 in all of them.
pub fn transmittance_threshold(counts: &Counts, reference: f64, background: f64) -> f64 {
    let (low, high) = (counts.low, counts.high);
    let hist = counts.histogram(low, high, MOST);
    let bin = |t: f64| (t / (high - low) * MOST as f64) as i64;
    let (a, b) = (bin(reference), bin(background));
    let (start, stop) = (a.min(b), a.max(b));
    let Some(&first) = peaks(&hist, start, stop).first() else { return reference };
    let stop = lowest(&hist, start.max(0) as usize, first) as i64;
    let bent = curvature(&hist, low as f32, high as f32);
    let at = peaks(&bent, start, stop).first().copied().unwrap_or(start.max(0) as usize);
    low + at as f64 * (high - low) / MOST as f64
}

/// A threshold and the mean of the bootstrapped thresholds on either side of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold { pub value: f64, pub above: f64, pub below: f64 }

/// Applies `rule` to the counts and to `draws` random draws of `part` of all pixels (PLImig: 200 and 0.25).
pub fn bootstrap(counts: &Counts, part: f64, draws: usize, seed: u64, rule: impl Fn(&Counts) -> f64 + Sync) -> Threshold {
    assert!(part > 0.0, "bismuth::pli: draw a positive part of the pixels");
    let value = rule(counts);
    let mut drawn = vec![0.0; draws];
    each(drawn.iter_mut().enumerate(), |(i, out)| *out = rule(&counts.draw(part, &mut Random::new(seed ^ (i as u64) << 32))));
    let mean = |keep: &dyn Fn(f64) -> bool| {
        let kept: Vec<f64> = drawn.iter().copied().filter(|&t| keep(t)).collect();
        if kept.is_empty() { value } else { kept.iter().sum::<f64>() / kept.len() as f64 }
    };
    Threshold { value, above: mean(&|t| t >= value), below: mean(&|t| t < value && t > 0.0) }
}

/// Probability that a pixel is strongly myelinated: near 1 for low transmittance or high retardation.
/// PLImig computes this through an angle and a distance; the two cancel to `erfc(sqrt(2) (t - r)) / 2`.
pub fn probability(transmittance: &[f32], retardation: &[f32], t: &Threshold, r: &Threshold, out: &mut [f32]) {
    assert!(transmittance.len() == retardation.len() && out.len() == retardation.len(), "bismuth::pli: images of equal size needed");
    let side = |v: f64, t: &Threshold| (v - t.value) / if v < t.value { t.below } else { t.above };
    let part = 1 << 16;
    each(out.chunks_mut(part).zip(transmittance.chunks(part)).zip(retardation.chunks(part)), |((out, a), b)| {
        for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
            *out = (0.5 * erfc(core::f64::consts::SQRT_2 * (side(a.into(), t) - side(b.into(), r)))) as f32;
        }
    });
}
/// Complementary error function with a relative error below 1.2e-7 (W. H. Press et al., Numerical Recipes, 6.2).
fn erfc(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    const C: [f64; 10] = [-1.265_512_23, 1.000_023_68, 0.374_091_96, 0.096_784_18, -0.186_288_06, 0.278_868_07, -1.135_203_98, 1.488_515_87, -0.822_152_23, 0.170_872_77];
    let e = t * (-x * x + C.iter().rev().fold(0.0, |s, c| s * t + c)).exp();
    if x >= 0.0 { e } else { 2.0 - e }
}
