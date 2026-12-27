//! Bootstrapped thresholds between strongly and weakly myelinated tissue, and the probability map made from them.
//!
//! Method and rules for the thresholds: PLImig by J. A. Reuter and M. Menzel et al., Sci. Rep. 12:4328 (2022),
//! doi:10.1038/s41598-022-08140-0. The functions `retardation_threshold`, `transmittance_threshold`, `peaks`, `curvature`
//! and `peak_width` follow its source code, Copyright (c) 2021 Forschungszentrum Jülich / Jan André Reuter, under the MIT
//! License in LICENSE-PLImig.txt.
//!
//! PLImig draws a quarter of all pixels at random, 200 times, and makes histograms of every draw. A threshold depends on
//! a draw only through these histograms. Here the image is read once, into a histogram of 65536 fine bins. How many of the
//! drawn pixels lie below a bin edge follows a binomial distribution, given the numbers at the nearest edges already
//! known. So a draw takes one random number per edge the rule asks for, however many pixels there are, and has exactly the
//! distribution of PLImig's draws. Bin edges move by at most 1/256 of a bin.
use super::{lane, load, math::erfc, L};
use super::each;
use std::sync::{Arc, Mutex};

const FINE: usize = 1 << 16;
const LEAST: usize = 64;
const MOST: usize = 256;

/// Counts of an image in 65536 bins between its smallest (at least 0) and largest value, or of pixels drawn from it.
#[derive(Debug)]
pub struct Counts {
    pub low: f64,
    pub high: f64,
    /// Pixels that are exactly 0, which marks masked background.
    zeros: u64,
    /// Where the first fine bin starts, and the width of all.
    grid: [f64; 2],
    /// Number of the image's pixels before every fine bin, and in all.
    before: Arc<Vec<u64>>,
    /// For drawn pixels: the edges looked at so far and the number of drawn pixels before them.
    drawn: Option<Mutex<(Vec<(usize, u64)>, Random)>>,
}
impl Counts {
    /// Reads an image. Values that are not finite are left out.
    pub fn of(image: &[f32]) -> Self {
        let (low, high) = ends(image);
        Self::between(image, low, high)
    }
    /// Reads the values from `low` to `high`, which are at least 0.
    pub(super) fn between(image: &[f32], low: f32, high: f32) -> Self {
        let mut counter = Counter::new(low, high);
        counter.add(image);
        counter.done()
    }
    /// Number of pixels from about `value` on, to one of the 65536 bins.
    pub(super) fn above(&self, value: f64) -> u64 { self.before[FINE] - self.before[((value - self.grid[0]) / self.grid[1]).clamp(0.0, FINE as f64) as usize] }
    pub fn total(&self) -> u64 { self.up_to(&[FINE])[0] }

    /// Number of pixels before the given fine bins, which are in rising order.
    fn up_to(&self, edges: &[usize]) -> Vec<u64> {
        let Some(drawn) = &self.drawn else { return edges.iter().map(|&e| self.before[e]).collect() };
        let (known, random) = &mut *drawn.lock().unwrap();
        let (mut next, mut all, mut out) = (0, Vec::with_capacity(known.len() + edges.len()), Vec::with_capacity(edges.len()));
        for &edge in edges {
            while known[next].0 < edge { all.push(known[next]); next += 1 }
            let (b, up) = known[next];
            if b == edge { out.push(up); continue }
            // The pixels between two known edges fall on either side of a new one like coins with this chance.
            let (a, low) = all[all.len() - 1];
            let chance = (self.before[edge] - self.before[a]) as f64 / ((self.before[b] - self.before[a]) as f64).max(1.0);
            let count = low + random.binomial(up - low, chance);
            all.push((edge, count));
            out.push(count);
        }
        all.extend_from_slice(&known[next..]);
        *known = all;
        out
    }

    /// `part` times as many pixels drawn at random, each pixel any number of times.
    fn draw(&self, part: f64, seed: u64) -> Self {
        let total = (self.total() as f64 * part).round() as u64;
        let mut out = Self { before: self.before.clone(), drawn: Some(Mutex::new((vec![(0, 0), (FINE, total)], Random::new(seed)))), ..*self };
        if total == 0 { out.high = out.low; return out }
        // The draw has its own smallest and largest value.
        let find = |count: u64| {
            let (mut low, mut high) = (0, FINE);
            while high - low > 1 { let mid = (low + high) / 2; if out.up_to(&[mid])[0] > count { high = mid } else { low = mid } }
            low
        };
        let (first, last) = (find(0), find(total - 1));
        let at_zero = if first == 0 && self.zeros > 0 { out.up_to(&[1])[0] } else { 0 };
        out.zeros = Random::new(!seed).binomial(at_zero, self.zeros as f64 / self.before[1].max(1) as f64);
        out.low = self.grid[0] + first as f64 * self.grid[1];
        out.high = self.grid[0] + (last + 1) as f64 * self.grid[1];
        out
    }

    /// Histogram of `count` equal bins from `from` to `to`.
    pub(super) fn histogram(&self, from: f64, to: f64, count: usize) -> Vec<f32> {
        let edge = |i: usize| ((from + (to - from) * i as f64 / count as f64 - self.grid[0]) / self.grid[1] - 0.5).ceil().max(0.0).min(FINE as f64) as usize;
        self.up_to(&(0..=count).map(edge).collect::<Vec<_>>()).windows(2).map(|w| (w[1] - w[0]) as f32).collect()
    }
}
/// Adds up the counts of an image that comes in several parts.
pub(super) struct Counter { low: f32, high: f32, bins: Vec<u64>, zeros: u64 }
impl Counter {
    /// For the values from `low` to `high`, which are at least 0.
    pub fn new(low: f32, high: f32) -> Self { Self { low, high, bins: vec![0; FINE + 1], zeros: 0 } }
    fn empty(&self) -> bool { !(self.low < self.high && self.high < f32::INFINITY) }
    pub fn add(&mut self, image: &[f32]) {
        if self.empty() { return }
        let (low, high) = (self.low, self.high);
        let scale = (FINE as f64 / (f64::from(high) - f64::from(low))) as f32;
        let total = Mutex::new((&mut self.bins, &mut self.zeros));
        each(image.chunks(image.len().div_ceil(64).max(1 << 18)), |part| {
            let mut own = vec![0u32; FINE];
            for part in part.chunks(1 << 30) {
                let mut zeros = 0;
                for &v in part {
                    if v >= low && v <= high { own[(((v - low) * scale) as usize).min(FINE - 1)] += 1; zeros += u64::from(v == 0.0) }
                }
                let mut total = total.lock().unwrap();
                for (t, o) in total.0[1..].iter_mut().zip(&mut own) { *t += u64::from(core::mem::take(o)) }
                *total.1 += zeros;
            }
        });
    }
    pub fn done(self) -> Counts {
        let (from, to) = (f64::from(self.low), f64::from(self.high));
        if self.empty() { return Counts { low: from, high: from, zeros: 0, grid: [from, 1.0], before: Arc::new(self.bins), drawn: None } }
        let mut before = self.bins;
        for i in 0..FINE { before[i + 1] += before[i] }
        Counts { low: from, high: to, zeros: self.zeros, grid: [from, (to - from) / FINE as f64], before: Arc::new(before), drawn: None }
    }
}
/// Smallest and largest finite value, both at least 0.
pub(super) fn ends(image: &[f32]) -> (f32, f32) {
    let ends = Mutex::new((f32::INFINITY, f32::NEG_INFINITY));
    each(image.chunks(1 << 18), |part| {
        let (low, high) = span(part);
        let mut e = ends.lock().unwrap();
        *e = (e.0.min(low), e.1.max(high));
    });
    let (low, high) = ends.into_inner().unwrap();
    (low.max(0.0), high)
}
wide! {
fn span [] [] (image: &[f32]) -> (f32, f32) {
    let (mut low, mut high) = ([f32::INFINITY; 16], [f32::NEG_INFINITY; 16]);
    for part in image.chunks(16) {
        let part: [f32; 16] = part.first_chunk().copied().unwrap_or_else(|| core::array::from_fn(|l| part[l % part.len()]));
        for l in 0..16 {
            let v = if part[l].abs() < f32::INFINITY { part[l] } else { f32::NAN }; // compares as false below
            low[l] = if v < low[l] { v } else { low[l] };
            high[l] = if v > high[l] { v } else { high[l] };
        }
    }
    (low.iter().copied().fold(f32::INFINITY, f32::min), high.iter().copied().fold(f32::NEG_INFINITY, f32::max))
} }

/// Small, fast generator (xoshiro256++, D. Blackman and S. Vigna) with a seed per draw, so results can be repeated.
#[derive(Debug)]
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
    /// How many of `n` coins with chance `p` show heads: adding up the probabilities if few are expected, else the exact
    /// rejection method BTRS (W. Hörmann, J. Stat. Comput. Simul. 46, 1993).
    fn binomial(&mut self, n: u64, p: f64) -> u64 {
        if p > 0.5 { return n - self.binomial(n, 1.0 - p) }
        if n == 0 || p <= 0.0 { return 0 }
        let (all, mean, odds) = (n as f64, n as f64 * p, p / (1.0 - p));
        if mean < 10.0 {
            let (mut left, mut chance, mut k) = (self.unit(), (all * (-p).ln_1p()).exp(), 0u64);
            while left > chance && k < n && chance > 0.0 { left -= chance; k += 1; chance *= odds * (n - k + 1) as f64 / k as f64 }
            return k;
        }
        let root = (mean * (1.0 - p)).sqrt();
        let b = 1.15 + 2.53 * root;
        let a = -0.0873 + 0.0248 * b + 0.01 * p;
        let (edge, alpha, top) = (0.92 - 4.2 / b, (2.83 + 5.1 / b) * root, ((all + 1.0) * p).floor());
        loop {
            let (u, v) = (self.unit() - 0.5, self.unit());
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + mean + 0.5).floor();
            if us >= 0.07 && v <= edge { return k as u64 }
            if k < 0.0 || k > all { continue }
            let limit = ln_factorial(top) + ln_factorial(all - top) - ln_factorial(k) - ln_factorial(all - k) + (k - top) * odds.ln();
            if (v * alpha / (a / (us * us) + b)).ln() <= limit { return k as u64 }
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
pub(super) fn highest(h: &[f32], from: usize, to: usize) -> usize {
    let (from, to) = (from.min(h.len() - 1), to.min(h.len()));
    (from..to).fold(from, |m, i| if h[i] > h[m] { i } else { m })
}
fn lowest(h: &[f32], from: usize, to: usize) -> usize { (from..to.min(h.len())).fold(from, |m, i| if h[i] < h[m] { i } else { m }) }

/// Curvature of the histogram seen as a curve; its first peak marks where the slope flattens out.
fn curvature(h: &[f32], low: f32, high: f32) -> Vec<f32> {
    let step = (high - low).abs() / h.len() as f32;
    let mut out = vec![0.0; h.len()];
    // Without a width, or with one whose square vanishes, there is no slope.
    if !(step * step > 0.0) { return out }
    for i in 1..h.len() - 1 {
        let d1 = (h[i + 1] - h[i - 1]) / (2.0 * step);
        let d2 = (h[i + 1] - 2.0 * h[i] + h[i - 1]) / (step * step);
        out[i] = d2 / (1.0 + d1 * d1).powf(1.5);
    }
    out
}

/// Peaks between `start` and `stop` that stand out by at least 1% of the largest value there. PLImig never looks at the first
/// bin when it measures by how much, so it misses peaks that rise from nowhere but there.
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
        for &v in h[..p].iter().rev().take_while(|&&v| v <= h[p]) { left = left.min(v) }
        let mut i = p + 1;
        while i < h.len() && h[i] <= h[p] { right = right.min(h[i]); i += 1 }
        (h[p] - left.max(right)) / top >= 0.01
    });
    found
}
/// Bins after the peak until the count falls to half.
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
    // Without a peak the first bin is often the lowest and has no width. Then the whole histogram is searched. PLImig
    // searches all of it or nothing, depending on how its scaling rounds.
    let width = if hist[first] > 0.0 { peak_width(&hist[first..], 0) } else { MOST };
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

/// Transmittance above which a pixel shows the glass slide and no tissue: the bend before the last and highest peak.
pub fn background_level(counts: &Counts) -> f64 {
    let low = counts.low;
    let hist = counts.histogram(low, counts.high, MOST);
    let high = low + highest(&hist, MOST / 3, MOST) as f64 * (counts.high - low) / MOST as f64;
    let (hist, end) = (counts.histogram(low, high, MOST), MOST - 1);
    let start = match peaks(&hist, MOST as i64 / 2, end as i64 - 1).last() {
        Some(&last) => lowest(&hist, last, end),
        None => end.saturating_sub(10 * hist[..=end].iter().rev().take_while(|&&v| v > hist[end] * 0.5).count().min(end)),
    };
    if end - start < 2 { return low + start as f64 * (high - low) / MOST as f64 }
    let (mut bins, mut start, mut stop, mut level) = (LEAST, (start * LEAST / MOST).min(LEAST - 1), LEAST, low);
    while bins <= MOST {
        let bent = curvature(&normalized(counts.histogram(low, high, bins)), low as f32, high as f32);
        let bin = peaks(&bent, start as i64 + 1, stop as i64 - 1).last().copied().unwrap_or_else(|| highest(&bent, start, stop));
        level = low + bin as f64 * (high - low) / bins as f64;
        start = (2 * bin).saturating_sub(1);
        bins *= 2;
        stop = bins;
    }
    level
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

/// Retardation of weakly myelinated fibres lying in the section: the first bend after the peak of the histogram, which
/// has 256 bins from 0 to 1 and is read with 64, 128 and 256.
pub(super) fn weak_retardation(counts: &[f32]) -> f64 {
    let (mut bins, mut start, mut stop, mut bin) = (LEAST, 0i64, LEAST as i64 / 2, 0);
    while bins <= MOST {
        let hist = normalized(counts.chunks(MOST / bins).map(|c| c.iter().sum()).collect());
        if let Some(&last) = peaks(&hist, start, stop).last() { start = last as i64 }
        let bent = normalized(curvature(&hist, 0.0, 1.0));
        bin = peaks(&bent, start, stop).first().copied().unwrap_or_else(|| highest(&bent, start as usize, stop as usize));
        start = (2 * bin as i64 - 5).max(0);
        stop = (2 * bin as i64 + 5).min(2 * bins as i64);
        bins *= 2;
    }
    bin as f64 / MOST as f64
}

/// A threshold and the mean of the bootstrapped thresholds on either side of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold { pub value: f64, pub above: f64, pub below: f64 }

/// Applies `rule` to the counts and to `draws` random draws of `part` of all pixels (PLImig: 200 and 0.25).
pub fn bootstrap(counts: &Counts, part: f64, draws: usize, seed: u64, rule: impl Fn(&Counts) -> f64 + Sync) -> Threshold {
    assert!(part > 0.0 && part.is_finite(), "bismuth::pli: draw a positive part of the pixels");
    let value = rule(counts);
    let mut drawn = vec![0.0; draws];
    each(drawn.iter_mut().enumerate(), |(i, out)| *out = rule(&counts.draw(part, seed ^ (i as u64) << 32)));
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
    let part = 1 << 16;
    each(out.chunks_mut(part).zip(transmittance.chunks(part)).zip(retardation.chunks(part)), |((out, a), b)| map(a, b, t, r, out));
}
wide! {
fn map [] [] (transmittance: &[f32], retardation: &[f32], t: &Threshold, r: &Threshold, out: &mut [f32]) {
    // A threshold of 0 stands for a very small one, so that a pixel exactly at it has the distance 0 and not NaN.
    let scale = |t: &Threshold| [t.below, t.above].map(|v| core::f64::consts::SQRT_2 / if v == 0.0 { 1e-100 } else { v });
    let ([t_below, t_above], [r_below, r_above]) = (scale(t), scale(r));
    for ((out, a), b) in out.chunks_mut(L).zip(transmittance.chunks(L)).zip(retardation.chunks(L)) {
        let (a, b) = (load(a), load(b));
        let (a, b) = (lane(|l| a[l] - t.value), lane(|l| b[l] - r.value));
        let e = erfc(&lane(|l| a[l] * if a[l] < 0.0 { t_below } else { t_above } - b[l] * if b[l] < 0.0 { r_below } else { r_above }));
        for (out, e) in out.iter_mut().zip(e) { *out = (0.5 * e) as f32 }
    }
} }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn histograms_without_a_width_have_no_bend() {
        for (low, high) in [(0.5, 0.5), (0.0, 1e-25), (0.0, f32::NAN)] { assert_eq!(curvature(&[0.0, 1.0, 0.0, 3.0], low, high), [0.0; 4]) }
        assert!(curvature(&[0.0, 1.0, 0.0, 3.0], 0.0, 1.0)[1] < 0.0);
    }

    #[test]
    fn a_peak_may_rise_from_the_first_bin() {
        assert_eq!(peaks(&[0.0, 5.0, 2.0, 1.0, 9.0, 3.0, 0.0, 0.0], 0, 8), [1, 4]);
        assert_eq!(peaks(&[4.99, 5.0, 2.0, 1.0, 9.0, 3.0, 0.0, 0.0], 0, 8), [4]); // it stands out by too little
    }

    #[test]
    fn draws_need_a_finite_part() {
        let counts = Counts::of(&[0.0, 0.25, 0.5, 1.0]);
        for part in [0.0, -1.0, f64::NAN, f64::INFINITY] { assert!(std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| bootstrap(&counts, part, 2, 1, |c| c.high))).is_err(), "{part}") }
        assert_eq!(bootstrap(&counts, 0.5, 2, 1, |_| 0.5).value, 0.5);
    }

    #[test]
    fn retardation_without_a_peak_is_searched_everywhere() {
        // Even counts that start to rise at 0.4, and many saturated pixels.
        let mut image = vec![1.0f32; 400_000];
        for b in 0..256 { for k in 0..400 + 40 * i32::max(b - 102, 0) { image.push((b as f32 + (k as f32 + 0.5) / 7000.0) / 256.0) } }
        image.push(0.0);
        let found = retardation_threshold(&Counts::of(&image));
        assert!((found - 0.4).abs() < 0.03, "{found}");
    }

    #[test]
    fn drawn_counts_are_binomial_and_agree() {
        let image: Vec<f32> = (0..100_000u64).map(|i| ((i * i * 7919 % 100_003) as f32 / 100_003.0).powi(3)).collect();
        let counts = Counts::of(&image);
        let whole = counts.histogram(0.0, 1.0, 16);
        let (mut sum, mut square) = ([0.0; 16], [0.0; 16]);
        for seed in 0..2000 {
            let draw = counts.draw(0.25, seed);
            // Asked in any order, all histograms show the same pixels.
            let some = draw.histogram(0.2, 0.7, 40);
            let (fine, coarse) = (draw.histogram(0.0, 1.0, 64), draw.histogram(0.0, 1.0, 16));
            assert!(fine.chunks(4).zip(&coarse).all(|(f, &c)| f.iter().sum::<f32>() == c) && coarse.iter().sum::<f32>() == 25_000.0);
            assert_eq!(some, draw.histogram(0.2, 0.7, 40));
            for (i, &c) in coarse.iter().enumerate() { sum[i] += f64::from(c); square[i] += f64::from(c * c) }
        }
        for i in 0..16 {
            let (p, mean) = (f64::from(whole[i]) / 1e5, sum[i] / 2000.0);
            let (right, spread) = (25_000.0 * p, 25_000.0 * p * (1.0 - p));
            assert!((mean - right).abs() < 4.0 * (spread / 2000.0).sqrt(), "bin {i}: mean {mean}, not {right}");
            assert!(((square[i] / 2000.0 - mean * mean) / spread - 1.0).abs() < 0.13, "bin {i}: spread");
        }
        // Few and many coins, rare and common heads.
        let mut random = Random::new(3);
        for (n, p) in [(1, 0.3), (12, 0.5), (1000, 0.002), (1000, 0.4), (5_000_000, 0.7), (5_000_000, 1e-7)] {
            let v: Vec<f64> = (0..40_000).map(|_| random.binomial(n, p) as f64).collect();
            let mean = v.iter().sum::<f64>() / 4e4;
            let (right, spread) = (n as f64 * p, n as f64 * p * (1.0 - p));
            assert!((mean - right).abs() < 4.5 * (spread / 4e4).sqrt(), "{n} {p}: {mean}");
            assert!((v.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4e4 / spread - 1.0).abs() < 0.06, "{n} {p}: spread");
        }
        assert_eq!((random.binomial(9, 0.0), random.binomial(9, 1.0), random.binomial(0, 0.5)), (0, 9, 0));
    }
}
