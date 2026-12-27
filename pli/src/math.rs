//! Elementary functions for eight numbers side by side. Relative errors stay below 2e-8, less than an f32 can show.
use super::{lane, Lane, L};

/// `e^x`; numbers below -700 count as -700. Infinite where `e^x` is too large for an f64, and NaN for NaN.
#[inline(always)]
pub fn exp(x: &Lane) -> Lane {
    lane(|l| {
        let x = if x[l] < -700.0 { -700.0 } else { x[l] };
        // 2^52 + 2^51 rounds to a whole number and leaves it in the lowest bits.
        const ROUND: f64 = 6_755_399_441_055_744.0;
        let k = (x * core::f64::consts::LOG2_E + ROUND) - ROUND;
        let r = x - k * core::f64::consts::LN_2;
        let p = 1.0 + r * (1.0 + r * (1.0 / 2.0 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0 + r / 40320.0)))))));
        // Half of the power of two, because 2^1024 is not a number.
        let y = p * f64::from_bits((k + 1022.0 + ROUND).to_bits() << 52) * 2.0;
        if x > 709.782_712_893_384 { f64::INFINITY } else { y }
    })
}
/// Natural logarithm of positive normal numbers.
#[inline(always)]
pub fn ln(x: &Lane) -> Lane {
    lane(|l| {
        // Moves the mantissa into 1/sqrt(2)..sqrt(2) by taking the exponent of x / sqrt(1/2).
        const HALF: u64 = 0x3FE6_A09E_667F_3BCD;
        let bits = x[l].to_bits().wrapping_sub(HALF).wrapping_add(1023 << 52);
        let k = f64::from_bits((bits >> 52) | (0x433 << 52)) - 4_503_599_627_371_519.0;
        let m = f64::from_bits((bits & ((1 << 52) - 1)).wrapping_add(HALF));
        let s = (m - 1.0) / (m + 1.0);
        let q = s * s;
        k * core::f64::consts::LN_2 + 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (1.0 / 5.0 + q * (1.0 / 7.0 + q * (1.0 / 9.0 + q / 11.0)))))
    })
}
/// Arc sine of numbers from 0 to 1. The rational approximation is that of `asinf` in FreeBSD's libm.
#[inline(always)]
pub fn asin(x: &Lane) -> Lane {
    lane(|l| {
        let x = x[l];
        let (half, z) = (x < 0.5, if x < 0.5 { x * x } else { 0.5 * (1.0 - x) });
        let s = if half { x } else { z.sqrt() };
        let p = z * (1.666_658_669_7e-1 + z * (-4.274_342_209_1e-2 + z * -8.656_363_003_0e-3)) / (1.0 - 0.706_629_633_90 * z);
        let a = s + s * p;
        if half { a } else { core::f64::consts::FRAC_PI_2 - 2.0 * a }
    })
}
/// Replaces results for angles above `most`, where the reduction to a quarter turn loses digits, by those of the standard
/// library. NaN stays NaN without it.
macro_rules! far { ($a:ident, $s:ident, $c:ident, $most:literal) => {
    if $a.iter().any(|a| a.abs() > $most) {
        for ((a, s), c) in $a.iter().zip(&mut $s).zip(&mut $c) { if a.abs() > $most { (*s, *c) = a.sin_cos() } }
    }
} }
/// Sine and cosine to about 2e-14 for angles of a few turns, and to a few more digits of the angle itself for larger ones.
#[inline(always)]
pub fn sin_cos(a: &Lane) -> (Lane, Lane) {
    let (mut s, mut c) = ([0.0; L], [0.0; L]);
    for l in 0..L {
        const ROUND: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52: adding it rounds to the nearest integer
        let q = (a[l] * core::f64::consts::FRAC_2_PI + ROUND) - ROUND;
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
    far!(a, s, c, 1e6); // up to here the first product of the reduction is exact
    (s, c)
}
/// Sine and cosine to about 1e-7 for angles of a few turns. Polynomials of `sinf` and `cosf` in S. Moshier's Cephes.
#[inline(always)]
pub fn sin_cos_f32(a: &[f32; 2 * L]) -> ([f32; 2 * L], [f32; 2 * L]) {
    let (mut s, mut c) = ([0.0; 2 * L], [0.0; 2 * L]);
    for l in 0..2 * L {
        const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: leaves the number of quarter turns in the lowest bits
        let turns = a[l] * core::f32::consts::FRAC_2_PI + ROUND;
        let (q, quarter) = (turns - ROUND, turns.to_bits());
        let r = a[l] - q * 1.570_312_5 - q * 4.837_513e-4 - q * 7.549_79e-8;
        let z = r * r;
        let sin = r + r * z * (-1.666_665_5e-1 + z * (8.332_161e-3 - z * 1.951_529_6e-4));
        let cos = 1.0 - 0.5 * z + z * z * (4.166_664_6e-2 + z * (-1.388_731_6e-3 + z * 2.443_315_7e-5));
        let (big, small) = if quarter & 1 == 1 { (cos, sin) } else { (sin, cos) };
        s[l] = f32::from_bits(big.to_bits() ^ ((quarter & 2) << 30));
        c[l] = f32::from_bits(small.to_bits() ^ ((quarter.wrapping_add(1) & 2) << 30));
    }
    far!(a, s, c, 1e3);
    (s, c)
}
/// Angle of the point (x, y), from -pi to pi. The polynomial is that of `atanf` in FreeBSD's libm.
#[inline(always)]
pub fn atan2(y: &Lane, x: &Lane) -> Lane {
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    lane(|l| {
        let (a, b) = (x[l].abs(), y[l].abs());
        let (small, big) = if a < b { (a, b) } else { (b, a) };
        let near = small > 0.414_213_562 * big;
        let (up, down) = if near { (small - big, small + big) } else { (small, big) };
        let t = up / if down > 0.0 { down } else { 1.0 };
        let z = t * t;
        let t = t - t * z * (3.333_332_836_6e-1 + z * (-1.999_915_838_2e-1 + z * (1.425_363_570_5e-1 + z * (-1.064_801_737_7e-1 + z * 6.168_760_731_8e-2))));
        let t = if near { FRAC_PI_4 + t } else { t };
        let t = if a < b { FRAC_PI_2 - t } else { t };
        let t = if x[l] < 0.0 { PI - t } else { t };
        if y[l] < 0.0 { -t } else { t }
    })
}
/// Complementary error function with a relative error below 1.2e-7 (W. H. Press et al., Numerical Recipes, 6.2).
#[inline(always)]
pub fn erfc(x: &Lane) -> Lane {
    const C: [f64; 10] = [-1.265_512_23, 1.000_023_68, 0.374_091_96, 0.096_784_18, -0.186_288_06, 0.278_868_07, -1.135_203_98, 1.488_515_87, -0.822_152_23, 0.170_872_77];
    let t = lane(|l| 1.0 / (1.0 + 0.5 * x[l].abs()));
    let mut s = [0.0; L];
    for c in C.iter().rev() { s = lane(|l| s[l] * t[l] + c) }
    let e = exp(&lane(|l| s[l] - x[l] * x[l]));
    lane(|l| if x[l] >= 0.0 { t[l] * e[l] } else { 2.0 - t[l] * e[l] })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn agrees_with_std() {
        let worst = |ours: fn(&Lane) -> Lane, std: fn(f64) -> f64, from: f64, to: f64| (0..=4000).fold(0.0f64, |w, i| {
            let x = from + (to - from) * f64::from(i) / 4000.0;
            let (a, b) = (ours(&[x; 8])[3], std(x));
            w.max((a - b).abs() / b.abs().max(1e-300).min(1.0))
        });
        assert!(worst(exp, f64::exp, -690.0, 3.0) < 1e-8);
        for x in [100.0, 690.0, 700.0, 709.0, 709.4, 709.78] { assert!((exp(&[x; 8])[5] / f64::exp(x) - 1.0).abs() < 1e-8, "{x}") }
        for x in [709.79, 710.0, 1e4, 1e300, f64::INFINITY] { assert_eq!(exp(&[x; 8])[2], f64::INFINITY, "{x}") }
        assert!(exp(&[f64::NAN; 8])[4].is_nan() && erfc(&[f64::NAN; 8])[4].is_nan());
        for x in [-701.0, -1e300, f64::NEG_INFINITY] { assert!((0.0..1e-300).contains(&exp(&[x; 8])[1])) }
        assert!(worst(ln, f64::ln, 1e-6, 0.99) < 1e-8 && worst(ln, f64::ln, 1.01, 50.0) < 1e-8);
        assert!(worst(asin, f64::asin, 1e-6, 1.0) < 2e-8);
        assert_eq!((ln(&[1.0; 8])[0], asin(&[0.0; 8])[0]), (0.0, 0.0));
        assert!((erfc(&[0.5; 8])[0] - 0.479_500_122_186_953_5).abs() < 1e-7 && (erfc(&[-0.5; 8])[0] - 1.520_499_877_813_046_5).abs() < 1e-7);
        for i in 0..1000 {
            let a = f64::from(i) * 0.012 - 6.0;
            let (s, c) = sin_cos(&[a; 8]);
            assert!((s[1] - a.sin()).abs() < 3e-14 && (c[1] - a.cos()).abs() < 3e-14);
            assert!((atan2(&[3.0 * s[1]; 8], &[3.0 * c[1]; 8])[2] - a.sin().atan2(a.cos())).abs() < 2e-8);
        }
        for i in 0..20_000 {
            let a = i as f32 * 1e-3 - 10.0;
            let (s, c) = sin_cos_f32(&[a; 16]);
            assert!((f64::from(s[9]) - f64::from(a).sin()).abs() < 1.2e-7 && (f64::from(c[9]) - f64::from(a).cos()).abs() < 1.2e-7, "{a}");
        }
        assert_eq!(atan2(&[0.0; 8], &[0.0; 8])[0], 0.0);
        // Wherever an angle lies among others, and however large it is.
        for i in 0..2000 {
            let a = 1.013f64.powi(i) * if i % 2 == 0 { 1.0 } else { -1.0 };
            let mut all = [0.5; 8];
            all[i as usize % 8] = a;
            let (s, c) = sin_cos(&all);
            for l in 0..8 { assert!((s[l] - all[l].sin()).abs() < 3e-14 && (c[l] - all[l].cos()).abs() < 3e-14, "{all:?}: {s:?}") }
            let mut all = [0.5f32; 16];
            all[i as usize % 16] = a as f32;
            let (s, c) = sin_cos_f32(&all);
            for l in (0..16).filter(|&l| all[l].is_finite()) {
                let a = f64::from(all[l]);
                assert!((f64::from(s[l]) - a.sin()).abs() < 2e-7 && (f64::from(c[l]) - a.cos()).abs() < 2e-7, "{a}: {} {}", s[l], c[l]);
            }
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (s, c) = sin_cos(&[0.0, bad, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            assert!(s[1].is_nan() && c[1].is_nan() && (s[0], c[7]) == (0.0, 1.0));
            let (s, c) = sin_cos_f32(&[bad as f32; 16]);
            assert!(s.iter().chain(&c).all(|v| v.is_nan()));
        }
        assert!(erfc(&[f64::INFINITY; 8])[0] == 0.0 || erfc(&[1e5; 8])[0] < 1e-300);
    }
}
