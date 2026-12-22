//! From the transmittance and retardation of a brain section to masks, a myelin map and the inclination of the fibres.
//!
//! Steps and rules: PLImig by J. A. Reuter and M. Menzel et al., Sci. Rep. 12:4328 (2022), doi:10.1038/s41598-022-08140-0.
//! They follow its source code, Copyright (c) 2021 Forschungszentrum Jülich / Jan André Reuter, under the MIT License in
//! LICENSE-PLImig.txt. Four things differ. The medians are exact; PLImig's sorting stops before its last pass. Regions are
//! connected across all eight neighbours everywhere; PLImig misses some diagonal ones between its blocks. Random draws
//! have a seed, so the same section gives the same result. And a retardation histogram without a distinct peak is always
//! searched as a whole; in PLImig a rounding error decides that.
use super::{filter, lane, load, math::{asin, ln}, threshold::{self, Counts, Threshold}, settle, L};
use super::each;
use core::f64::consts::FRAC_PI_2;
use core::ops::Range;

/// Values of the mask besides 0 for the glass slide.
pub const GRAY: u8 = 100;
pub const WHITE: u8 = 200;

/// How to analyse a section. Levels given here are used as they are instead of being searched for.
#[derive(Clone, Copy, Debug)]
pub struct Settings<'a> {
    /// Radius of the median filters, in pixels.
    pub radius: usize,
    /// Size of the region with the strongest retardation, as a part of the tissue.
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
/// Histogram of the `bin` of every pixel that has one below `count`.
fn tally(len: usize, count: usize, bin: impl Fn(usize) -> usize + Sync) -> Vec<f32> {
    let parts = pieces(len, |range| {
        let mut own = vec![0u32; count + 1];
        for i in range { own[bin(i).min(count)] += 1 }
        own
    });
    (0..count).map(|b| parts.iter().map(|p| u64::from(p[b])).sum::<u64>() as f32).collect()
}
/// Mean of the values at `at`, or of all.
fn mean(image: &[f32], at: Option<&[usize]>) -> f64 {
    match at {
        Some(at) => at.iter().map(|&i| f64::from(image[i])).sum::<f64>() / at.len().max(1) as f64,
        None => pieces(image.len(), |r| image[r].iter().map(|&v| f64::from(v)).sum::<f64>()).iter().sum::<f64>() / image.len() as f64,
    }
}

/// Sets of connected pixels that grow pixel by pixel.
struct Regions {
    columns: isize,
    /// 1 + position in `sets` of every pixel added.
    place: Vec<u32>,
    /// The set above each one, or itself, and its size.
    sets: Vec<(u32, u32)>,
    best: (u32, u32),
}
impl Regions {
    fn new(pixels: usize, columns: usize) -> Self { Self { columns: columns as isize, place: vec![0; pixels], sets: Vec::new(), best: (0, 0) } }
    fn clear(&mut self, pixels: &[Vec<usize>]) {
        for &i in pixels.iter().flatten() { self.place[i] = 0 }
        self.sets.clear();
        self.best = (0, 0);
    }
    fn root(&mut self, mut s: u32) -> u32 {
        while self.sets[s as usize].0 != s { let up = self.sets[self.sets[s as usize].0 as usize].0; self.sets[s as usize].0 = up; s = up }
        s
    }
    fn add(&mut self, pixel: usize) {
        let mut own = self.sets.len() as u32;
        self.sets.push((own, 1));
        self.place[pixel] = own + 1;
        let (x, w) = (pixel as isize % self.columns, self.columns);
        for dy in [-w, 0, w] { for dx in -1..=1 {
            let near = pixel as isize + dy + dx;
            if x + dx < 0 || x + dx >= w || near < 0 || near >= self.place.len() as isize { continue }
            let Some(other) = self.place[near as usize].checked_sub(1) else { continue };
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
struct Limits { low: f32, scale: f32, limits: Vec<f32>, /** Pixels from each limit to the next. */ counts: Vec<f32> }
const LIMITS: usize = 256;
impl Limits {
    fn of(image: &[f32]) -> Self {
        let (low, high) = threshold::ends(image);
        let (from, to, scale) = (f64::from(low), f64::from(high), LIMITS as f32 / (high - low));
        Self {
            low, scale,
            limits: (0..LIMITS).map(|b| ((to - from) * b as f64 / LIMITS as f64 + from) as f32).collect(),
            counts: tally(image.len(), LIMITS, |i| (((image[i] - low) * scale) as usize).min(LIMITS - 1)),
        }
    }
    /// How many limits `v` exceeds. It exceeds the lowest ones.
    fn below(&self, v: f32) -> usize {
        let mut b = (((v - self.low) * self.scale) as usize).min(LIMITS - 1) + 1;
        while b > 0 && v <= self.limits[b - 1] { b -= 1 }
        while b < LIMITS && v > self.limits[b] { b += 1 }
        b
    }
}

/// The connected region of highest values that has about `part` of all pixels `inside`, in rising order. `None` stands
/// for the whole image, if there is no such region.
///
/// PLImig looks for a limit that leaves a region of 0.9 to 1.1 times the wanted size: it halves an interval of 256 limits
/// and finds all regions of the whole image at each step. A region only grows when the limit falls. So here pixels are added
/// from the highest value down, until the region is too large. That gives its size at every higher limit at once, and touches
/// a few thousand pixels instead of all. The limits tried, and with them the result, are those of PLImig.
fn brightest(image: &[f32], ranks: &Limits, regions: &mut Regions, part: f64, inside: &[u8]) -> Option<Vec<usize>> {
    let goal = pieces(image.len(), |r| inside[r].iter().map(|&i| u32::from(i > 0)).sum::<u32>()).iter().map(|&c| f64::from(c)).sum::<f64>() * part;
    let (mut top, mut sum) = (LIMITS - 1, 0.0);
    while sum < 1.5 * goal && top > 0 { sum += f64::from(ranks.counts[top]); top -= 1 }

    // Size of the largest region at every limit from the highest down, and the pixels that exceed no higher one.
    let (mut sizes, mut found) = (Vec::new(), vec![Vec::new(); LIMITS]);
    let (mut from, mut want) = (LIMITS, 16.0 * goal);
    while from > 0 && !(from <= top && sizes.last().is_some_and(|&s: &u32| f64::from(s) > 1.1 * goal)) {
        // Collects the pixels of the next few limits, and of more each time.
        let (mut to, mut sum) = (from, 0.0);
        while to > 0 && (sum == 0.0 || sum < want) { to -= 1; sum += f64::from(ranks.counts[to]) }
        want *= 4.0;
        for piece in pieces(image.len(), |r| {
            let mut own = Vec::new();
            for (at, (values, inside)) in r.clone().step_by(64).zip(image[r.clone()].chunks(64).zip(inside[r].chunks(64))) {
                if !values.iter().fold(false, |any, &v| any | (v > ranks.limits[to])) { continue }
                for (i, (&v, &inside)) in values.iter().zip(inside).enumerate() {
                    if v > ranks.limits[to] && inside > 0 { let b = ranks.below(v); if b <= from { own.push((b - 1, at + i)) } }
                }
            }
            own
        }) { for (b, i) in piece { found[b].push(i) } }
        for b in (to..from).rev() {
            for &i in &found[b] { regions.add(i) }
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
    regions.clear(&found);
    let last = last?;
    for b in (last..LIMITS).rev() { for &i in &found[b] { regions.add(i) } }
    let best = regions.best.0;
    let mut out: Vec<usize> = found[last..].iter().flatten().copied().filter(|&i| { let s = regions.place[i] - 1; regions.root(s) == best }).collect();
    out.sort_unstable();
    regions.clear(&found);
    Some(out)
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
/// Smallest and largest value of the tissue. `spare` is overwritten.
fn ends(image: &[f32], known: Option<&[u8]>, spare: &mut [f32]) -> (f64, f64) {
    let (low, high) = match known {
        None => threshold::ends(image),
        Some(known) => {
            each(spare.chunks_mut(PART).zip(image.chunks(PART)).zip(known.chunks(PART)), |((out, v), k)| for ((out, &v), &k) in out.iter_mut().zip(v).zip(k) { *out = if k > 0 { v } else { f32::NAN } });
            threshold::ends(spare)
        }
    };
    (low.into(), high.into())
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

/// Analyses a section with rows of `columns` pixels. `transmittance` must be relative to the light without tissue.
pub fn analyse(transmittance: &[f32], retardation: &[f32], columns: usize, set: &Settings, maps: &mut Maps) -> Levels {
    let (n, known) = (transmittance.len(), set.mask);
    start(transmittance, retardation, columns, set.radius, known, maps);
    let ((low, clear), (least, most)) = (ends(maps.transmittance, known, maps.inclination), ends(retardation, known, maps.retardation));
    // A mask leaves no glass slide to look for. Then the brightest tissue ends the search for the threshold.
    let background = set.background.unwrap_or_else(|| if known.is_some() { clear } else { threshold::background_level(&Counts::between(maps.transmittance, low as f32, clear as f32)) });
    let none = Threshold { value: 0.0, above: 0.0, below: 0.0 };
    let mut levels = Levels { background, reference: 0.0, transmittance: none, retardation: none, gray: 0.0, dark: 0.0, strong: 0.0, weak: 0.0, clear, least, usual: 0.0 };
    cover(&levels, retardation, known, maps);
    let (t, r) = (&*maps.inclination, &*maps.retardation);

    // Gray and white matter.
    let (ranks, mut regions) = (Limits::of(r), Regions::new(n, columns));
    levels.reference = set.reference.unwrap_or_else(|| mean(t, brightest(r, &ranks, &mut regions, set.region, maps.mask).as_deref()));
    let level = |given: Option<f64>, image, low: f64, high: f64, seed, rule: &(dyn Fn(&Counts) -> f64 + Sync)| {
        let mut found = threshold::bootstrap(&Counts::between(image, low as f32, high as f32), set.part, set.draws, seed, rule);
        if let Some(value) = given { found = Threshold { value, above: value, below: value } }
        found
    };
    levels.retardation = level(set.retardation, r, least, most, set.seed, &threshold::retardation_threshold);
    levels.transmittance = level(set.transmittance, t, low, clear, !set.seed, &|c| threshold::transmittance_threshold(c, levels.reference, background));
    let sums = pieces(n, |i| r[i].iter().fold([0.0; 2], |[a, b], &v| { let v = f64::from(v); [a + v, b + v * v] })).iter().fold([0.0; 2], |s, p| [s[0] + p[0], s[1] + p[1]]);
    let average = sums[0] / n as f64;
    levels.usual = average + 2.0 * (sums[1] / n as f64 - average * average).max(0.0).sqrt();
    sort(&levels, known, maps);

    // Reference values for the inclination, from the original transmittance filtered within each kind of tissue.
    filter::refine(transmittance, maps.mask, columns, set.radius, maps.transmittance);
    let (t, r, p, mask) = (&*maps.transmittance, &*maps.retardation, &*maps.probability, &*maps.mask);
    let peak = tally(n, 1000, |i| if mask[i] == GRAY && p[i] < 0.05 && t[i] >= 0.0 { (f64::from(t[i]) * 1000.0) as usize } else { 1000 });
    levels.gray = threshold::highest(&peak, 0, 1000) as f64 / 1000.0;
    let region = brightest(r, &ranks, &mut regions, set.region, mask);
    let sure = |i: &usize| p[*i] > 0.9;
    let core: Vec<usize> = match &region { Some(at) => at.iter().copied().filter(sure).collect(), None => pieces(n, |i| i.filter(sure).collect::<Vec<_>>()).concat() };
    levels.dark = if core.is_empty() { mean(t, region.as_deref()) } else { mean(t, Some(&core)) };
    // PLImig takes the mean of the highest tenth, but caps its size at one pixel. That leaves the highest bin.
    levels.strong = if core.len() < 10 { 1.0 } else {
        core.iter().map(|&i| (f64::from(r[i]) * 256.0) as usize).filter(|&b| b < 256).max().filter(|&b| b > 0).map_or(1.0, |b| b as f64 / 256.0)
    };
    levels.weak = threshold::weak_retardation(&tally(n, 256, |i| if p[i] < 0.05 && r[i] >= 1e-10 { (f64::from(r[i]) * 256.0) as usize } else { 256 }));
    finish(&levels, maps);
    levels
}

/// Computes a part of a section from the `levels` of the whole. The results have the same bits as those of `analyse`, except
/// in the `2 * radius` rows and columns next to a side at which the section goes on.
pub fn region(transmittance: &[f32], retardation: &[f32], columns: usize, radius: usize, mask: Option<&[u8]>, levels: &Levels, maps: &mut Maps) {
    start(transmittance, retardation, columns, radius, mask, maps);
    cover(levels, retardation, mask, maps);
    sort(levels, mask, maps);
    filter::refine(transmittance, maps.mask, columns, radius, maps.transmittance);
    finish(levels, maps);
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
            let mut regions = Regions::new(image.len(), columns);
            for part in [0.0, 1e-3, 0.01, 0.1, 0.4, 0.9] {
                let (ours, theirs) = (brightest(&image, &Limits::of(&image), &mut regions, part, &inside), plain(&image, columns, part, &inside));
                // Of several largest regions either may be meant.
                assert_eq!(ours.as_ref().map(Vec::len), theirs.as_ref().map(Vec::len), "{rows} x {columns}, {part}");
                found += usize::from(ours.is_some() && ours == theirs);
            }
        }
        assert!(found > 250, "{found}");
    }
}
