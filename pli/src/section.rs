//! From the transmittance and retardation of a brain section to masks, a myelin map and the inclination of the fibres.
//!
//! Steps and rules: PLImig by J. A. Reuter and M. Menzel et al., Sci. Rep. 12:4328 (2022), doi:10.1038/s41598-022-08140-0.
//! They follow its source code, Copyright (c) 2021 Forschungszentrum Jülich / Jan André Reuter, under the MIT License in
//! LICENSE-PLImig.txt. Four things differ. The medians are exact; PLImig's sorting stops before its last pass. Regions are
//! connected across all eight neighbours everywhere; PLImig misses some diagonal ones between its blocks. Random draws
//! have a seed, so the same section gives the same result. And a retardation histogram without a distinct peak is always
//! searched as a whole; in PLImig a rounding error decides that.
use super::{filter, lane, load, math::{asin, ln}, threshold::{self, Counter, Counts, Threshold}, settle, L};
use super::each;
use core::f64::consts::FRAC_PI_2;
use core::ops::Range;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Values of the mask besides 0 for the glass slide.
pub const GRAY: u8 = 100;
pub const WHITE: u8 = 200;

/// How to analyse a section. Levels given here are used as they are instead of being searched for.
#[derive(Clone, Copy, Debug)]
pub struct Settings<'a> {
    /// Radius of the median filters, in pixels.
    pub radius: usize,
    /// Size of the region with the strongest retardation, as a part of the tissue, from 0 to 1.
    pub region: f64,
    /// Random draws for the myelin map, and the part of all pixels in each.
    pub draws: usize,
    pub part: f64,
    pub seed: u64,
    pub background: Option<f64>,
    pub reference: Option<f64>,
    pub transmittance: Option<f64>,
    pub retardation: Option<f64>,
    /// A mask from elsewhere: 0 for pixels to leave out, `GRAY` or `WHITE` where the kind of tissue is known, and any other
    /// value where it is to be found out. What the images show outside has no influence on the tissue in the results.
    pub mask: Option<&'a [u8]>,
}
impl Default for Settings<'_> {
    fn default() -> Self { Self { radius: 5, region: 1e-4, draws: 200, part: 0.25, seed: 1, background: None, reference: None, transmittance: None, retardation: None, mask: None } }
}

/// What was found out about a section, and all that `region` needs of it. Names in brackets are those of PLImig.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// Transmittance above which a pixel shows the glass slide (`T_back`).
    pub background: f64,
    /// Mean transmittance of the connected region with the strongest retardation (`T_ref`).
    pub reference: f64,
    /// Below this transmittance (`T_thres`) or above this retardation (`R_thres`) tissue is strongly myelinated.
    pub transmittance: Threshold,
    pub retardation: Threshold,
    /// Most frequent transmittance of weakly myelinated tissue (`T_M`).
    pub gray: f64,
    /// Transmittance of fibres lying in the section (`T_c`).
    pub dark: f64,
    /// Retardation of fibres lying in the section, for strongly and weakly myelinated tissue (`R_refHM`, `R_refLM`).
    pub strong: f64,
    pub weak: f64,
    /// Largest transmittance and smallest retardation, which the glass slide is set to.
    pub clear: f64,
    pub least: f64,
    /// Mean of the retardation and twice its standard deviation. Weakly myelinated tissue below shows no fibres.
    pub usual: f64,
}

/// The resulting images, all of the size of the section.
pub struct Maps<'a> {
    /// The transmittance after a median filter that keeps gray and white matter apart.
    pub transmittance: &'a mut [f32],
    /// The retardation, with the glass slide set to the smallest value.
    pub retardation: &'a mut [f32],
    /// 0 for the glass slide, `GRAY` or `WHITE`.
    pub mask: &'a mut [u8],
    /// Probability of strong myelination.
    pub probability: &'a mut [f32],
    /// Angle between the fibres and the section, in degrees; 90 on the glass slide.
    pub inclination: &'a mut [f32],
    /// Where the inclination reached a limit. 1 and 3: 0 degrees, 2 and 4: 90 degrees, each with a retardation above
    /// `strong` or not. Else 0.
    pub saturation: &'a mut [u8],
    /// 1 where weakly myelinated tissue shows no more retardation than average, so its orientation means little.
    pub fibreless: &'a mut [u8],
}

const PART: usize = 1 << 16;
/// Applies `f` to pieces of `0..len` on all threads and returns the results in order.
fn pieces<T: Send>(len: usize, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
    let mut out: Vec<Option<T>> = (0..len.div_ceil(PART)).map(|_| None).collect();
    each(out.iter_mut().enumerate(), |(i, out)| *out = Some(f(i * PART..((i + 1) * PART).min(len))));
    out.into_iter().flatten().collect()
}
/// Adds to `total` how often every `bin` below its length occurs.
fn tally(total: &mut [u64], len: usize, bin: impl Fn(usize) -> usize + Sync) {
    let count = total.len();
    for part in pieces(len, |range| {
        let mut own = vec![0u32; count + 1];
        for i in range { own[bin(i).min(count)] += 1 }
        own
    }) { for (t, p) in total.iter_mut().zip(part) { *t += u64::from(p) } }
}
fn floats(counts: &[u64]) -> Vec<f32> { counts.iter().map(|&c| c as f32).collect() }

/// What a pass over the section shows. Each stage needs the levels found in the ones before.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum Stage {
    /// The filtered transmittance and the measured retardation. Outside of a mask from elsewhere they are no numbers.
    Filtered,
    /// The glass slide is set to the largest transmittance and the smallest retardation. The mask marks the tissue in which
    /// the reference is looked for.
    Covered,
    /// Gray and white matter are told apart, and the original transmittance is filtered within each.
    Sorted,
}
/// Whole rows of the section in a pass. `first` is the number of their first pixel.
struct View<'a> { first: usize, t: &'a [f32], r: &'a [f32], p: &'a [f32], mask: &'a [u8] }
/// Shows all rows in rising order, in one view or in several.
type Pass<'a> = dyn FnMut(Stage, &Levels, &mut dyn FnMut(&View)) + 'a;

/// Sums over all pixels. Every `PART` pixels are added up on their own, so the bits do not depend on the views.
struct Sum<const N: usize> { done: [f64; N], open: [f64; N], pixels: usize }
impl<const N: usize> Sum<N> {
    fn new() -> Self { Self { done: [0.0; N], open: [0.0; N], pixels: 0 } }
    fn add(&mut self, len: usize, value: impl Fn(usize) -> [f64; N] + Sync) {
        let (before, open) = (self.pixels % PART, self.open);
        let mut sums = vec![[0.0; N]; (before + len).div_ceil(PART)];
        each(sums.iter_mut().enumerate(), |(k, out)| {
            let range = (k * PART).max(before) - before..((k + 1) * PART).min(before + len) - before;
            *out = range.map(&value).fold(if k == 0 { open } else { [0.0; N] }, |s, v| core::array::from_fn(|i| s[i] + v[i]));
        });
        self.pixels += len;
        self.open = if self.pixels % PART > 0 { sums.pop().unwrap_or(open) } else { [0.0; N] };
        for s in sums { for (d, s) in self.done.iter_mut().zip(s) { *d += s } }
    }
    fn total(&self) -> [f64; N] { core::array::from_fn(|i| self.done[i] + self.open[i]) }
}

/// Sets of connected pixels that grow pixel by pixel.
struct Regions {
    pixels: usize,
    columns: isize,
    /// Position in `sets` of every pixel added.
    place: HashMap<usize, u32, BuildHasherDefault<Spread>>,
    /// The set above each one, or itself, and its size.
    sets: Vec<(u32, u32)>,
    best: (u32, u32),
}
/// Spreads the numbers of pixels over a table.
#[derive(Default)]
struct Spread(u64);
impl Hasher for Spread {
    fn write(&mut self, bytes: &[u8]) { for &b in bytes { self.write_usize(self.0 as usize ^ usize::from(b)) } }
    fn write_usize(&mut self, v: usize) { let v = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15); self.0 = v ^ (v >> 32) }
    fn finish(&self) -> u64 { self.0 }
}
impl Regions {
    fn new(pixels: usize, columns: usize) -> Self { Self { pixels, columns: columns as isize, place: HashMap::default(), sets: Vec::new(), best: (0, 0) } }
    fn root(&mut self, mut s: u32) -> u32 {
        while self.sets[s as usize].0 != s { let up = self.sets[self.sets[s as usize].0 as usize].0; self.sets[s as usize].0 = up; s = up }
        s
    }
    fn add(&mut self, pixel: usize) {
        let mut own = u32::try_from(self.sets.len()).expect("bismuth::pli: too many bright pixels");
        self.sets.push((own, 1));
        self.place.insert(pixel, own);
        let (x, w) = (pixel as isize % self.columns, self.columns);
        for dy in [-w, 0, w] { for dx in -1..=1 {
            let near = pixel as isize + dy + dx;
            if (dy, dx) == (0, 0) || x + dx < 0 || x + dx >= w || near < 0 || near >= self.pixels as isize { continue }
            let Some(&other) = self.place.get(&(near as usize)) else { continue };
            let other = self.root(other);
            if other == own { continue }
            let (a, b) = if self.sets[own as usize].1 >= self.sets[other as usize].1 { (own, other) } else { (other, own) };
            self.sets[b as usize].0 = a;
            self.sets[a as usize].1 += self.sets[b as usize].1;
            own = a;
        } }
        if self.sets[own as usize].1 > self.best.1 { self.best = (own, self.sets[own as usize].1) }
    }
}

/// The limits PLImig compares an image with, in 256 equal steps from its smallest to its largest value.
struct Limits { low: f32, scale: f32, limits: Vec<f32>, /** Pixels from each limit to the next. */ counts: Vec<u64> }
const LIMITS: usize = 256;
impl Limits {
    fn new((low, high): (f32, f32)) -> Self {
        let (from, to) = (f64::from(low), f64::from(high));
        Self { low, scale: LIMITS as f32 / (high - low), limits: (0..LIMITS).map(|b| ((to - from) * b as f64 / LIMITS as f64 + from) as f32).collect(), counts: vec![0; LIMITS] }
    }
    fn count(&mut self, image: &[f32]) {
        let (low, scale) = (self.low, self.scale);
        tally(&mut self.counts, image.len(), |i| (((image[i] - low) * scale) as usize).min(LIMITS - 1));
    }
    /// How many limits `v` exceeds. It exceeds the lowest ones.
    fn below(&self, v: f32) -> usize {
        let mut b = (((v - self.low) * self.scale) as usize).min(LIMITS - 1) + 1;
        while b > 0 && v <= self.limits[b - 1] { b -= 1 }
        while b < LIMITS && v > self.limits[b] { b += 1 }
        b
    }
}

/// A pixel of the tissue with a high retardation, and what the images show there.
#[derive(Clone, Copy)]
struct Pixel { at: usize, t: f32, r: f32, p: f32 }
/// The pixels of the tissue above a limit, by the highest one each exceeds.
struct Bright { lists: Vec<Vec<Pixel>>, /** The lists from this limit on are complete. */ down: usize }
impl Bright {
    fn new() -> Self { Self { lists: vec![Vec::new(); LIMITS], down: LIMITS } }
    /// Adds the pixels of the lists from `to` on that are not complete.
    fn collect(&mut self, view: &View, ranks: &Limits, to: usize) {
        if to >= self.down { return }
        for piece in pieces(view.r.len(), |range| {
            let mut own = Vec::new();
            for (at, (values, inside)) in range.clone().step_by(64).zip(view.r[range.clone()].chunks(64).zip(view.mask[range].chunks(64))) {
                if !values.iter().fold(false, |any, &v| any | (v > ranks.limits[to])) { continue }
                for (i, (&r, &inside)) in values.iter().zip(inside).enumerate() {
                    if r > ranks.limits[to] && inside > 0 { let b = ranks.below(r); if b <= self.down { own.push((b - 1, Pixel { at: view.first + at + i, t: view.t[at + i], r, p: view.p[at + i] })) } }
                }
            }
            own
        }) { for (b, pixel) in piece { self.lists[b].push(pixel) } }
    }
}
fn mean(pixels: &[Pixel]) -> f64 { pixels.iter().map(|p| f64::from(p.t)).sum::<f64>() / pixels.len().max(1) as f64 }

/// A section that is looked at in passes.
struct Section<'a> { pixels: usize, columns: usize, pass: &'a mut Pass<'a> }
impl Section<'_> {
    fn look(&mut self, stage: Stage, levels: &Levels, mut see: impl FnMut(&View)) { (self.pass)(stage, levels, &mut see) }
    /// Mean transmittance of all pixels.
    fn average(&mut self, stage: Stage, levels: &Levels) -> f64 {
        let mut sum = Sum::new();
        self.look(stage, levels, |v| sum.add(v.t.len(), |i| [f64::from(v.t[i])]));
        sum.total()[0] / self.pixels as f64
    }
    /// The connected region of highest retardation that has about `goal` pixels, in rising order. `None` stands for the
    /// whole image, if there is no such region.
    ///
    /// PLImig looks for a limit that leaves a region of 0.9 to 1.1 times the wanted size: it halves an interval of 256 limits
    /// and finds all regions of the whole image at each step. A region only grows when the limit falls. So here pixels are
    /// added from the highest value down, until the region is too large. That gives its size at every higher limit at once,
    /// and touches less than 1% of the pixels. The limits tried, and with them the result, are those of PLImig.
    fn brightest(&mut self, stage: Stage, levels: &Levels, ranks: &Limits, goal: f64, bright: &mut Bright) -> Option<Vec<Pixel>> {
        let (mut top, mut sum) = (LIMITS - 1, 0.0);
        while sum < 1.5 * goal && top > 0 { sum += ranks.counts[top] as f64; top -= 1 }

        // Size of the largest region at every limit from the highest down.
        let (mut sizes, mut regions) = (Vec::new(), Regions::new(self.pixels, self.columns));
        let (mut from, mut want) = (LIMITS, 16.0 * goal);
        while from > 0 && !(from <= top && sizes.last().is_some_and(|&s: &u32| f64::from(s) > 1.1 * goal)) {
            // The pixels of the next few limits, and of more each time.
            let (mut to, mut sum) = (from, 0.0);
            while to > 0 && (sum == 0.0 || sum < want) { to -= 1; sum += ranks.counts[to] as f64 }
            want *= 4.0;
            if to < bright.down {
                self.look(stage, levels, |v| bright.collect(v, ranks, to));
                bright.down = to;
            }
            for b in (to..from).rev() {
                for pixel in &bright.lists[b] { regions.add(pixel.at) }
                sizes.push(regions.best.1);
            }
            from = to;
        }
        let size = |limit: usize| sizes.get(LIMITS - 1 - limit).map_or(f64::INFINITY, |&s| f64::from(s));
        let (mut least, mut most, mut at, mut last) = (0, top, top, None);
        while most > least + 1 && at < LIMITS {
            last = Some(at);
            if size(at) < 0.9 * goal { most = at; at = ((at as f64 - (most - least) as f64 / 2.0) as usize).min(at - 1) }
            else if size(at) > 1.1 * goal { least = at; at = ((at as f64 + (most - least) as f64 / 2.0) as usize).max(at + 1) }
            else { break }
        }
        // Once more up to this limit, for the pixels of its largest region.
        let lists = &bright.lists[last?..];
        regions = Regions::new(self.pixels, self.columns);
        for pixel in lists.iter().rev().flatten() { regions.add(pixel.at) }
        let best = regions.best.0;
        let mut out: Vec<Pixel> = lists.iter().flatten().copied().filter(|p| { let s = regions.place[&p.at]; regions.root(s) == best }).collect();
        out.sort_unstable_by_key(|p| p.at);
        Some(out)
    }
}

/// Checks the sizes and filters the transmittance; with a mask, tissue and the rest apart.
fn start(transmittance: &[f32], retardation: &[f32], columns: usize, radius: usize, known: Option<&[u8]>, maps: &mut Maps) {
    let n = transmittance.len();
    let sizes = [retardation.len(), known.map_or(n, <[u8]>::len), maps.transmittance.len(), maps.retardation.len(), maps.mask.len(), maps.probability.len(), maps.inclination.len(), maps.saturation.len(), maps.fibreless.len()];
    assert!(n > 0 && columns > 0 && n % columns == 0 && sizes.iter().all(|&s| s == n), "bismuth::pli: images of equal size with full rows needed");
    for out in [&mut *maps.transmittance, maps.retardation, maps.probability, maps.inclination] { settle(out) }
    for out in [&mut *maps.mask, maps.saturation, maps.fibreless] { settle(out) }
    if let Some(known) = known {
        each(maps.mask.chunks_mut(PART).zip(known.chunks(PART)), |(tissue, known)| for (t, &k) in tissue.iter_mut().zip(known) { *t = u8::from(k > 0) });
    }
    filter::median(transmittance, known.map(|_| &*maps.mask), columns, radius, maps.transmittance);
}
/// Copies the images, without what lies outside of the mask, to the places that `cover` fills later.
fn hide(retardation: &[f32], known: &[u8], maps: &mut Maps) {
    for (image, out) in [(&*maps.transmittance, &mut *maps.inclination), (retardation, &mut *maps.retardation)] {
        each(out.chunks_mut(PART).zip(image.chunks(PART)).zip(known.chunks(PART)), |((out, v), k)| for ((out, &v), &k) in out.iter_mut().zip(v).zip(k) { *out = if k > 0 { v } else { f32::NAN } });
    }
}
/// Sets the glass slide to the largest transmittance and the smallest retardation. Until the inclination is known, its image
/// holds this transmittance, and the mask marks the tissue in which the reference is looked for.
fn cover(levels: &Levels, retardation: &[f32], known: Option<&[u8]>, maps: &mut Maps) {
    let (glass, clear, least) = (levels.background as f32, levels.clear as f32, levels.least as f32);
    let median = &*maps.transmittance;
    each(maps.inclination.chunks_mut(PART).zip(maps.retardation.chunks_mut(PART)).zip(maps.mask.chunks_mut(PART)).enumerate(), |(i, ((t, r), tissue))| {
        let at = i * PART..i * PART + t.len();
        let all = t.iter_mut().zip(r).zip(tissue).zip(median[at.clone()].iter().zip(&retardation[at.clone()]));
        match known {
            None => for (((t, r), tissue), (&t0, &r0)) in all {
                let slide = t0 > glass;
                *t = if slide { clear } else { t0 };
                *r = if slide { least } else { r0 };
                *tissue = u8::from((*r > 0.0) & (t0 > 0.0) & (t0 < glass));
            },
            Some(known) => for ((((t, r), tissue), (&t0, &r0)), &k) in all.zip(&known[at]) {
                (*t, *r, *tissue) = if k == 0 { (clear, least, 0) } else { (t0, r0, u8::from((r0 > 0.0) & (t0 > 0.0))) };
            },
        }
    });
}
/// Gray and white matter, and the probability of strong myelination.
fn sort(levels: &Levels, known: Option<&[u8]>, maps: &mut Maps) {
    let (t, r) = (&*maps.inclination, &*maps.retardation);
    let (dark, bright, glass) = (levels.transmittance.value as f32, levels.retardation.value as f32, if known.is_some() { f32::INFINITY } else { levels.background as f32 });
    threshold::probability(t, r, &levels.transmittance, &levels.retardation, maps.probability);
    each(maps.mask.chunks_mut(PART).zip(maps.probability.chunks_mut(PART)).enumerate(), |(i, (mask, p))| {
        let at = i * PART..i * PART + mask.len();
        for ((mask, &t), &r) in mask.iter_mut().zip(&t[at.clone()]).zip(&r[at.clone()]) {
            let (white, gray) = ((t < dark && t > 0.0) || r > bright, t >= dark && t <= glass && r <= bright);
            *mask = if gray { GRAY } else if white { WHITE } else { 0 };
        }
        let Some(known) = known else { return };
        for ((mask, p), &k) in mask.iter_mut().zip(p).zip(&known[at]) {
            if matches!(k, 0 | GRAY | WHITE) { *mask = k }
            if k == GRAY { *p = 0.0 } else if k == WHITE { *p = 1.0 }
        }
    });
}
/// The inclination and the maps of pixels where it means little.
fn finish(levels: &Levels, maps: &mut Maps) {
    let (t, r, p, mask) = (&*maps.transmittance, &*maps.retardation, &*maps.probability, &*maps.mask);
    let (peak, usual) = (levels.strong as f32, levels.usual as f32);
    each(maps.inclination.chunks_mut(PART).zip(maps.saturation.chunks_mut(PART)).zip(maps.fibreless.chunks_mut(PART)).enumerate(), |(i, ((inclination, saturation), fibreless))| {
        let at = i * PART..i * PART + inclination.len();
        incline(levels, &t[at.clone()], &r[at.clone()], &p[at.clone()], &mask[at.clone()], inclination);
        for ((s, &a), &r) in saturation.iter_mut().zip(&*inclination).zip(&r[at.clone()]) {
            let limit = u8::from(a <= 0.0) + 2 * u8::from(a >= 90.0);
            *s = limit + 2 * u8::from((limit > 0) & (r <= peak));
        }
        for ((f, &r), &m) in fibreless.iter_mut().zip(&r[at.clone()]).zip(&mask[at]) { *f = u8::from((r < usual) & (m == GRAY)) }
    });
}

/// Takes the images in `maps` from the stage before to this one.
fn advance(stage: Stage, transmittance: &[f32], retardation: &[f32], columns: usize, radius: usize, known: Option<&[u8]>, levels: &Levels, maps: &mut Maps) {
    match stage {
        Stage::Filtered => {
            start(transmittance, retardation, columns, radius, known, maps);
            if let Some(known) = known { hide(retardation, known, maps) }
        }
        Stage::Covered => cover(levels, retardation, known, maps),
        Stage::Sorted => {
            sort(levels, known, maps);
            filter::refine(transmittance, maps.mask, columns, radius, maps.transmittance);
        }
    }
}
/// The pixels `part` of the images at a stage.
fn view<'a>(stage: Stage, first: usize, part: Range<usize>, retardation: &'a [f32], masked: bool, maps: &'a Maps) -> View<'a> {
    let (t, r) = match stage {
        Stage::Filtered if !masked => (&*maps.transmittance, retardation),
        Stage::Filtered | Stage::Covered => (&*maps.inclination, &*maps.retardation),
        Stage::Sorted => (&*maps.transmittance, &*maps.retardation),
    };
    View { first, t: &t[part.clone()], r: &r[part.clone()], p: &maps.probability[part.clone()], mask: &maps.mask[part] }
}

const UNKNOWN: Levels = {
    let none = Threshold { value: 0.0, above: 0.0, below: 0.0 };
    Levels { background: 0.0, reference: 0.0, transmittance: none, retardation: none, gray: 0.0, dark: 0.0, strong: 0.0, weak: 0.0, clear: 0.0, least: 0.0, usual: 0.0 }
};
fn wider(a: &mut (f32, f32), image: &[f32]) { let b = threshold::ends(image); *a = (a.0.min(b.0), a.1.max(b.1)) }

/// Finds the levels of a section of `pixels` pixels that `pass` shows.
fn search(pixels: usize, columns: usize, set: &Settings, masked: bool, pass: &mut Pass) -> Levels {
    assert!((0.0..=1.0).contains(&set.region), "bismuth::pli: the region must be a part of the tissue, from 0 to 1"); // NaN is not
    let mut section = Section { pixels, columns, pass };
    let mut levels = UNKNOWN;
    let nothing = (f32::INFINITY, f32::NEG_INFINITY);

    let (mut light, mut delay) = (nothing, nothing);
    section.look(Stage::Filtered, &levels, |v| { wider(&mut light, v.t); wider(&mut delay, v.r) });
    (levels.clear, levels.least) = (light.1.into(), delay.0.into());
    // A mask leaves no glass slide to look for. Then the brightest tissue ends the search for the threshold.
    levels.background = set.background.unwrap_or_else(|| if masked { levels.clear } else {
        let mut counter = Counter::new(light.0, light.1);
        section.look(Stage::Filtered, &levels, |v| counter.add(v.t));
        threshold::background_level(&counter.done())
    });

    // Gray and white matter.
    let (mut ends, mut sums, mut tissue) = (nothing, Sum::new(), [0]);
    let (mut light, mut delay) = (Counter::new(light.0, light.1), Counter::new(delay.0, delay.1));
    section.look(Stage::Covered, &levels, |v| {
        wider(&mut ends, v.r);
        light.add(v.t);
        delay.add(v.r);
        // Pixels without a finite number would make the usual retardation, and with it the fibreless map, meaningless.
        sums.add(v.r.len(), |i| { let r = f64::from(v.r[i]); if r.is_finite() { [r, r * r, 1.0] } else { [0.0; 3] } });
        tally(&mut tissue, v.mask.len(), |i| usize::from(v.mask[i] == 0));
    });
    let (light, delay, [sum, squares, finite]) = (light.done(), delay.done(), sums.total());
    let average = sum / finite.max(1.0);
    levels.usual = average + 2.0 * (squares / finite.max(1.0) - average * average).max(0.0).sqrt();
    // The pass that counts the pixels above every limit also collects those that the search will probably need.
    let (mut ranks, mut bright, goal) = (Limits::new(ends), Bright::new(), tissue[0] as f64 * set.region);
    let mut down = (0..LIMITS).rev().find(|&b| delay.above(ranks.limits[b].into()) as f64 >= 16.0 * goal).unwrap_or(0);
    section.look(Stage::Covered, &levels, |v| {
        ranks.count(v.r);
        if set.reference.is_none() { bright.collect(v, &ranks, down) }
    });
    levels.reference = match set.reference {
        Some(value) => value,
        None => {
            bright.down = down;
            let region = section.brightest(Stage::Covered, &levels, &ranks, goal, &mut bright);
            down = bright.down;
            match region { Some(region) => mean(&region), None => section.average(Stage::Covered, &levels) }
        }
    };
    let level = |given: Option<f64>, counts: Counts, seed, rule: &(dyn Fn(&Counts) -> f64 + Sync)| {
        let found = threshold::bootstrap(&counts, set.part, set.draws, seed, rule);
        given.map_or(found, |value| Threshold { value, above: value, below: value })
    };
    levels.retardation = level(set.retardation, delay, set.seed, &threshold::retardation_threshold);
    levels.transmittance = level(set.transmittance, light, !set.seed, &|c| threshold::transmittance_threshold(c, levels.reference, levels.background));

    // Reference values for the inclination, from the original transmittance filtered within each kind of tissue.
    let (mut gray, mut weak, mut tissue) = ([0; 1000], [0; 256], [0]);
    bright = Bright::new();
    section.look(Stage::Sorted, &levels, |v| {
        let View { t, r, p, mask, .. } = *v;
        tally(&mut gray, t.len(), |i| if mask[i] == GRAY && p[i] < 0.05 && t[i] >= 0.0 { (f64::from(t[i]) * 1000.0) as usize } else { 1000 });
        tally(&mut weak, t.len(), |i| if p[i] < 0.05 && r[i] >= 1e-10 { (f64::from(r[i]) * 256.0) as usize } else { 256 });
        tally(&mut tissue, t.len(), |i| usize::from(mask[i] == 0));
        bright.collect(v, &ranks, down);
    });
    bright.down = down;
    levels.gray = threshold::highest(&floats(&gray), 0, 1000) as f64 / 1000.0;
    levels.weak = threshold::weak_retardation(&floats(&weak));
    let region = section.brightest(Stage::Sorted, &levels, &ranks, tissue[0] as f64 * set.region, &mut bright);
    // Number, sum of the transmittance and highest retardation, in 256 steps, of the pixels that are surely strongly myelinated.
    let mut core = (0usize, 0.0, 0);
    let mut add = |t: f32, r: f32| { let b = (f64::from(r) * 256.0) as usize; core = (core.0 + 1, core.1 + f64::from(t), if b < 256 { b.max(core.2) } else { core.2 }) };
    match &region {
        Some(region) => for p in region.iter().filter(|p| p.p > 0.9) { add(p.t, p.r) },
        None => section.look(Stage::Sorted, &levels, |v| for i in pieces(v.p.len(), |i| i.filter(|&i| v.p[i] > 0.9).collect::<Vec<_>>()).into_iter().flatten() { add(v.t[i], v.r[i]) }),
    }
    levels.dark = if core.0 > 0 { core.1 / core.0 as f64 } else { match &region { Some(region) => mean(region), None => section.average(Stage::Sorted, &levels) } };
    // PLImig takes the mean of the highest tenth, but caps its size at one pixel. That leaves the highest bin.
    levels.strong = if core.0 < 10 || core.2 == 0 { 1.0 } else { core.2 as f64 / 256.0 };
    levels
}

/// Analyses a section with rows of `columns` pixels. `transmittance` must be relative to the light without tissue.
pub fn analyse(transmittance: &[f32], retardation: &[f32], columns: usize, set: &Settings, maps: &mut Maps) -> Levels {
    let (n, known, mut made) = (transmittance.len(), set.mask, None);
    let levels = search(n, columns, set, known.is_some(), &mut |stage, levels, see| {
        for next in [Stage::Filtered, Stage::Covered, Stage::Sorted] {
            if made < Some(next) && next <= stage { advance(next, transmittance, retardation, columns, set.radius, known, levels, maps); made = Some(next) }
        }
        see(&view(stage, 0, 0..n, retardation, known.is_some(), maps));
    });
    finish(&levels, maps);
    levels
}

/// Computes a part of a section from the `levels` of the whole. The results have the same bits as those of `analyse`, except
/// in the `2 * radius` rows and columns next to a side at which the section goes on.
pub fn region(transmittance: &[f32], retardation: &[f32], columns: usize, radius: usize, mask: Option<&[u8]>, levels: &Levels, maps: &mut Maps) {
    for stage in [Stage::Filtered, Stage::Covered, Stage::Sorted] { advance(stage, transmittance, retardation, columns, radius, mask, levels, maps) }
    finish(levels, maps);
}

/// Fills the given rows of the transmittance and the retardation, and of the mask from elsewhere, which is empty if there is none.
pub type Load<'a> = dyn FnMut(Range<usize>, &mut [f32], &mut [f32], &mut [u8]) + 'a;
/// Takes the results for the given rows, and the transmittance after a plain median filter.
pub type Save<'a> = dyn FnMut(Range<usize>, &Maps, &[f32]) + 'a;

/// Does the work of `analyse` strip by strip, for sections that are too large for the memory. Results and levels have the
/// same bits. The section is loaded five times in rising order, seldom more often, and once more if the results are
/// wanted. Each time the strips end at multiples of `height`.
///
/// Memory is needed for `height + 4 * radius` rows, about 31 bytes per pixel, and for the pixels with the highest retardation,
/// which were less than 1% of all in measured sections, at about 60 bytes.
pub fn strips(rows: usize, columns: usize, height: usize, set: &Settings, masked: bool, load: &mut Load, mut save: Option<&mut Save>) -> Levels {
    assert!(rows > 0 && columns > 0 && set.mask.is_none(), "bismuth::pli: a section with pixels needed, and its mask in strips");
    let margin = 2 * set.radius;
    let height = height.clamp(margin + 1, rows.max(margin + 1));
    let n = rows.min(height + 2 * margin) * columns;
    let float = || vec![0.0f32; n];
    let (mut t, mut r, mut known) = (float(), float(), vec![0u8; if masked { n } else { 0 }]);
    let (mut a, mut b, mut c, mut d, mut m, mut s, mut f) = (float(), float(), float(), float(), vec![0u8; n], vec![0u8; n], vec![0u8; n]);
    let mut plain = Vec::new();
    // One pass: `last` also finishes the results and saves them.
    let mut walk = |stage: Stage, levels: &Levels, see: &mut dyn FnMut(&View), last: Option<&mut Save>| {
        // First row in memory, rows shown so far and rows loaded so far.
        let (mut top, mut seen, mut loaded, mut last) = (0, 0, 0, last);
        while loaded < rows {
            // The rows before the next one to show are still needed for the median filters.
            let keep = seen - margin.min(seen);
            let old = (keep - top) * columns..(loaded - top) * columns;
            t.copy_within(old.clone(), 0);
            r.copy_within(old.clone(), 0);
            if masked { known.copy_within(old, 0) }
            top = keep;
            let end = (loaded + height).min(rows);
            let new = (loaded - top) * columns..(end - top) * columns;
            load(loaded..end, &mut t[new.clone()], &mut r[new.clone()], if masked { &mut known[new.clone()] } else { &mut [] });
            loaded = end;
            let (ready, n) = (if end == rows { end } else { end - margin }, new.end);
            let (t, r, known) = (&t[..n], &r[..n], masked.then(|| &known[..n]));
            let part = (seen - top) * columns..(ready - top) * columns;
            let mut maps = Maps { transmittance: &mut a[..n], retardation: &mut b[..n], probability: &mut c[..n], inclination: &mut d[..n], mask: &mut m[..n], saturation: &mut s[..n], fibreless: &mut f[..n] };
            for next in [Stage::Filtered, Stage::Covered, Stage::Sorted] {
                if next > stage { break }
                advance(next, t, r, columns, set.radius, known, levels, &mut maps);
                if last.is_some() && next == Stage::Filtered {
                    plain.resize(n, 0.0);
                    if masked { filter::median(t, None, columns, set.radius, &mut plain) } else { plain.copy_from_slice(maps.transmittance) }
                }
            }
            if let Some(save) = &mut last {
                finish(levels, &mut maps);
                let maps = Maps {
                    transmittance: &mut maps.transmittance[part.clone()], retardation: &mut maps.retardation[part.clone()], probability: &mut maps.probability[part.clone()], inclination: &mut maps.inclination[part.clone()],
                    mask: &mut maps.mask[part.clone()], saturation: &mut maps.saturation[part.clone()], fibreless: &mut maps.fibreless[part.clone()],
                };
                save(seen..ready, &maps, &plain[part]);
            } else {
                see(&view(stage, seen * columns, part, r, masked, &maps));
            }
            seen = ready;
        }
    };
    let levels = search(rows * columns, columns, set, masked, &mut |stage, levels, see| walk(stage, levels, see, None));
    if let Some(save) = &mut save { walk(Stage::Sorted, &levels, &mut |_| {}, Some(*save)) }
    levels
}

wide! {
/// The inclination from transmittance, retardation and the probability of strong myelination.
fn incline [] [] (levels: &Levels, t: &[f32], r: &[f32], p: &[f32], mask: &[u8], out: &mut [f32]) {
    let one = |v: f64| asin(&[v; L])[0];
    let (strong, weak) = (one(levels.strong), one(levels.weak));
    let contrast = (levels.gray / levels.dark).max(1e-15).ln() / strong;
    for (((out, t), r), (p, mask)) in out.chunks_mut(L).zip(t.chunks(L)).zip(r.chunks(L)).zip(p.chunks(L).zip(mask.chunks(L))) {
        let (t, r, p) = (load(t), load(r), load(p));
        let p = lane(|l| if p[l] > 0.95 { 1.0 } else if p[l] < 0.05 { 0.0 } else { p[l] });
        let turn = asin(&lane(|l| if r[l] < 0.0 { 0.0 } else if r[l] < 1.0 { r[l] } else { 1.0 }));
        let depth = ln(&lane(|l| levels.gray.max(1e-300) / if t[l] > levels.dark { t[l] } else { levels.dark }));
        let part = lane(|l| {
            let depth = if depth[l] > 1e-15 { depth[l] } else { 1e-15 };
            let limit = weak * (1.0 - p[l]) + strong * p[l];
            turn[l] * (p[l] * contrast * limit + (1.0 - p[l]) * depth) / (depth * limit)
        });
        let flat = asin(&lane(|l| (if part[l] > 0.0 { if part[l] < 1.0 { part[l] } else { 1.0 } } else { 0.0 }).sqrt()));
        let angle: [f32; L] = core::array::from_fn(|l| ((FRAC_PI_2 - flat[l]) * (180.0 / core::f64::consts::PI)) as f32);
        for ((out, a), &mask) in out.iter_mut().zip(angle).zip(mask) { *out = if mask > 0 { a } else { 90.0 } }
    }
} }

#[cfg(test)]
mod tests {
    use super::*;
    /// PLImig's search word for word, with a flood fill at every limit.
    fn plain(image: &[f32], columns: usize, part: f64, inside: &[u8]) -> Option<Vec<usize>> {
        let (low, high) = image.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let goal = inside.iter().filter(|&&i| i > 0).count() as f64 * part;
        let mut counts = [0u32; 256];
        for &v in image { counts[(((v - low) * (256.0 / (high - low))) as usize).min(255)] += 1 }
        let (mut front, mut sum) = (255usize, 0);
        while f64::from(sum) < 1.5 * goal && front > 0 { sum += counts[front]; front -= 1 }
        let (mut most, mut least, mut found) = (front, 0, None);
        while most as i64 - least as i64 > 1 && front < 256 {
            let limit = ((f64::from(high) - f64::from(low)) * front as f64 / 256.0 + f64::from(low)) as f32;
            let mut left: Vec<bool> = image.iter().zip(inside).map(|(&v, &i)| v > limit && i > 0).collect();
            let mut best = Vec::new();
            for start in 0..image.len() {
                if !left[start] { continue }
                left[start] = false;
                let mut region = vec![start];
                let mut at = 0;
                while at < region.len() {
                    let (y, x) = ((region[at] / columns) as i64, (region[at] % columns) as i64);
                    for (dy, dx) in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] {
                        let j = ((y + dy) * columns as i64 + x + dx) as usize;
                        if x + dx >= 0 && x + dx < columns as i64 && j < image.len() && left[j] { left[j] = false; region.push(j) }
                    }
                    at += 1;
                }
                if region.len() > best.len() { best = region }
            }
            let size = best.len() as f64;
            best.sort_unstable();
            found = Some(best);
            if size < 0.9 * goal { most = front; front = (front as f64 - (most - least) as f64 / 2.0).min(front as f64 - 1.0) as usize }
            else if size > 1.1 * goal { least = front; front = (front as f64 + (most as f64 - least as f64) / 2.0).max(front as f64 + 1.0) as usize }
            else { break }
        }
        found
    }
    #[test]
    fn growing_regions_find_what_labelling_finds() {
        let mut seed = 5u64;
        let mut random = || { seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (seed >> 40) as f32 / (1u32 << 24) as f32 };
        let mut found = 0;
        for round in 0..60 {
            let (rows, columns) = (1 + (random() * 60.0) as usize, 1 + (random() * 70.0) as usize);
            let bumps: Vec<[f32; 4]> = (0..4).map(|_| [random() * rows as f32, random() * columns as f32, 2.0 + 15.0 * random(), random()]).collect();
            let noise = random() * 0.3;
            let image: Vec<f32> = (0..rows * columns).map(|i| {
                let (y, x) = ((i / columns) as f32, (i % columns) as f32);
                bumps.iter().map(|b| b[3] * (-((y - b[0]).powi(2) + (x - b[1]).powi(2)) / (b[2] * b[2])).exp()).sum::<f32>() + noise * random()
            }).collect();
            let inside: Vec<u8> = (0..image.len()).map(|i| u8::from(i % 7 > 0 || round % 2 == 0)).collect();
            let mut ranks = Limits::new(threshold::ends(&image));
            ranks.count(&image);
            let height = columns * (1 + round % 9);
            for part in [0.0, 1e-3, 0.01, 0.1, 0.4, 0.9] {
                let mut pass = |_: Stage, _: &Levels, see: &mut dyn FnMut(&View)| {
                    for (i, (r, mask)) in image.chunks(height).zip(inside.chunks(height)).enumerate() { see(&View { first: i * height, t: r, r, p: r, mask }) }
                };
                let goal = inside.iter().filter(|&&i| i > 0).count() as f64 * part;
                let ours = Section { pixels: image.len(), columns, pass: &mut pass }.brightest(Stage::Covered, &UNKNOWN, &ranks, goal, &mut Bright::new());
                let ours = ours.map(|o| o.iter().inspect(|p| assert_eq!(p.r, image[p.at])).map(|p| p.at).collect::<Vec<_>>());
                let theirs = plain(&image, columns, part, &inside);
                // Of several largest regions either may be meant.
                assert_eq!(ours.as_ref().map(Vec::len), theirs.as_ref().map(Vec::len), "{rows} x {columns}, {part}");
                found += usize::from(ours.is_some() && ours == theirs);
            }
        }
        assert!(found > 250, "{found}");
    }
}
