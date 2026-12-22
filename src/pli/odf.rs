//! Fibre orientation distributions: how the fibre axes inside a block of pixels are spread over the sphere.
//!
//! The coefficients of the spherical harmonics are plain averages over the pixels (A. Alimi et al., Med. Image Anal. 65,
//! 101760, 2020, doi:10.1016/j.media.2020.101760). Order and signs are those of fastPLI: even bands 0, 2, 4 ... and in each
//! band the orders from -l to l. The harmonics are built by recurrence for eight pixels at a time; no table is stored.
use super::{lane, Lane, L};
use crate::iterative::each;
use core::f64::consts::{FRAC_2_PI, PI};

/// Number of coefficients up to an even band.
pub fn coefficients(bands: usize) -> usize { (bands / 2 + 1) * (bands + 1) }

/// Distributions of all blocks of `block` pixels in a volume of `shape` pixels, both given as [sections, rows, columns].
/// Blocks at the far ends may be incomplete. Pixels whose angles are not finite, or whose `mask` is false, are left out.
/// Returns [`coefficients`] numbers for every block, blocks in the order of the pixels; empty blocks are 0.
pub fn distributions(shape: [usize; 3], block: [usize; 3], direction: &[f32], inclination: &[f32], mask: Option<&[bool]>, bands: usize) -> Vec<f32> {
    let pixels = shape.iter().try_fold(1usize, |n, &s| n.checked_mul(s)).expect("bismuth::pli: volume too large");
    assert!(direction.len() == pixels && inclination.len() == pixels && mask.is_none_or(|m| m.len() == pixels), "bismuth::pli: one direction, inclination and mask value per pixel");
    assert!(bands % 2 == 0 && bands <= 32 && block.iter().all(|&b| b > 0), "bismuth::pli: even bands up to 32 and blocks of at least one pixel");
    let (count, [nz, ny, nx]) = (coefficients(bands), shape);
    let blocks: [usize; 3] = core::array::from_fn(|i| shape[i].div_ceil(block[i]));
    let mut out = vec![0.0; blocks.iter().product::<usize>() * count];
    if out.is_empty() { return out }
    let steps = Steps::new(bands);
    // One task per row of blocks: tasks never share a block.
    each(out.chunks_mut(blocks[2] * count).enumerate(), |(row, out)| {
        let (bz, by) = (row / blocks[1], row % blocks[1]);
        let (mut sums, mut lanes) = (vec![[0.0; L]; count], [[0.0; L]; 2]);
        for (bx, out) in out.chunks_mut(count).enumerate() {
            sums.fill([0.0; L]);
            let (mut n, mut fill) = (0usize, 0);
            for z in bz * block[0]..((bz + 1) * block[0]).min(nz) { for y in by * block[1]..((by + 1) * block[1]).min(ny) {
                let line = (z * ny + y) * nx + bx * block[2]..(z * ny + y) * nx + ((bx + 1) * block[2]).min(nx);
                for i in line {
                    let (d, a) = (direction[i], inclination[i]);
                    if !(d.is_finite() && a.is_finite() && mask.is_none_or(|m| m[i])) { continue }
                    (lanes[0][fill], lanes[1][fill]) = (d.into(), a.into());
                    fill += 1;
                    if fill == L { add(&steps, &lanes[0], &lanes[1], L, &mut sums); (n, fill) = (n + L, 0) }
                }
            } }
            if fill > 0 { add(&steps, &lanes[0], &lanes[1], fill, &mut sums); n += fill }
            if n > 0 { for (out, s) in out.iter_mut().zip(&sums) { *out = (s.iter().sum::<f64>() / n as f64) as f32 } }
        }
    });
    out
}

/// Factors of the recurrence in the band: `P(m, m)` and, for l > m, `P(l) = a z P(l - 1) - b P(l - 2)`.
struct Steps { bands: usize, first: Vec<f64>, next: Vec<Vec<(f64, f64)>> }
impl Steps {
    fn new(bands: usize) -> Self {
        let mut first = vec![(0.25 / PI).sqrt()];
        for m in 1..=bands { first.push(-first[m - 1] * ((2 * m + 1) as f64 / (2 * m) as f64).sqrt()) }
        let next = (0..=bands).map(|m| (m + 1..=bands).map(|l| {
            let (l, m) = (l as f64, m as f64);
            let a = ((4.0 * l * l - 1.0) / (l * l - m * m)).sqrt();
            (a, a * (((l - 1.0) * (l - 1.0) - m * m) / (4.0 * (l - 1.0) * (l - 1.0) - 1.0)).max(0.0).sqrt())
        }).collect()).collect();
        Self { bands, first, next }
    }
}

wide! {
/// Adds the harmonics of the first `count` of eight axes.
fn add [] [] (steps: &Steps, direction: &Lane, inclination: &Lane, count: usize, sums: &mut [Lane]) {
    let ((sd, cd), (z, flat)) = (sin_cos(direction), sin_cos(inclination));
    let (x, y) = (lane(|l| flat[l] * cd[l]), lane(|l| flat[l] * sd[l]));
    let on = lane(|l| if l < count { 1.0 } else { 0.0 });
    // (x + iy)^m, times sqrt 2 for m > 0
    let (mut re, mut im) = (on, [0.0; L]);
    for m in 0..=steps.bands {
        if m > 0 {
            let old = re;
            for l in 0..L { re[l] = old[l] * x[l] - im[l] * y[l]; im[l] = old[l] * y[l] + im[l] * x[l] }
            if m == 1 { for l in 0..L { re[l] *= core::f64::consts::SQRT_2; im[l] *= core::f64::consts::SQRT_2 } }
        }
        let (mut last, mut p) = ([0.0; L], [steps.first[m]; L]);
        for band in m..=steps.bands {
            if band > m {
                let (a, b) = steps.next[m][band - m - 1];
                let new = lane(|l| a * z[l] * p[l] - b * last[l]);
                last = p;
                p = new;
            }
            if band % 2 == 0 {
                // Bands below hold band (band - 1) / 2 numbers; order 0 is in the middle of its band.
                let middle = band * (band - 1) / 2 + band;
                for l in 0..L { sums[middle + m][l] += p[l] * re[l] }
                if m > 0 { for l in 0..L { sums[middle - m][l] += p[l] * im[l] } }
            }
        }
    }
} }

/// Sine and cosine to about 1e-15 for angles of a few turns.
#[inline(always)]
fn sin_cos(a: &Lane) -> (Lane, Lane) {
    let (mut s, mut c) = ([0.0; L], [0.0; L]);
    for l in 0..L {
        const ROUND: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52: adding it rounds to the nearest integer
        let q = (a[l] * FRAC_2_PI + ROUND) - ROUND;
        let r = (a[l] - q * 1.570_796_326_734_125_6) - q * 6.077_100_506_506_192e-11;
        let z = r * r;
        let sin = r + r * z * (-1.0 / 6.0 + z * (1.0 / 120.0 + z * (-1.0 / 5040.0 + z * (1.0 / 362_880.0 + z * (-1.0 / 39_916_800.0 + z / 6_227_020_800.0)))));
        let cos = 1.0 + z * (-0.5 + z * (1.0 / 24.0 + z * (-1.0 / 720.0 + z * (1.0 / 40320.0 + z * (-1.0 / 3_628_800.0 + z * (1.0 / 479_001_600.0 - z / 87_178_291_200.0))))));
        let quarter = q - 4.0 * ((q * 0.25 - 0.375 + ROUND) - ROUND); // 0, 1, 2 or 3
        let odd = quarter == 1.0 || quarter == 3.0;
        let (big, small) = if odd { (cos, sin) } else { (sin, cos) };
        s[l] = if quarter >= 2.0 { -big } else { big };
        c[l] = if quarter == 1.0 || quarter == 2.0 { -small } else { small };
    }
    (s, c)
}
