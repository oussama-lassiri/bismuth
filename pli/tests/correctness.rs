//! 3D-PLI tools against the light model written out in full, closed formulas and simple statistics.
use bismuth_pli::align::{align, Map, STAY};
use bismuth_pli::odf::{coefficients, distributions};
use bismuth_pli::shared::fit_shared;
use bismuth_pli::slant::upright;
use bismuth_pli::threshold::{bootstrap, probability, retardation_threshold, transmittance_threshold, Counts, Threshold};
use bismuth_pli::tilt::{fit, fit_together, Fibre, Setup};
use std::f64::consts::{FRAC_PI_2, PI};

struct Random(u64);
impl Random {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 { (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (2.0 * PI * self.unit()).cos() }
}

fn axis(direction: f64, inclination: f64) -> [f64; 3] {
    [inclination.cos() * direction.cos(), inclination.cos() * direction.sin(), inclination.sin()]
}
/// Relative signal of every image: a rotation about the vertical, a tilt, and the rotation back, then the light model.
fn signal(setup: &Setup, direction: f64, inclination: f64, thickness: f64) -> Vec<f64> {
    let [x, y, z] = axis(direction, inclination);
    setup.tilts.iter().flat_map(|&(tilt, to)| {
        let (a, b) = (x * to.cos() + y * to.sin(), y * to.cos() - x * to.sin());
        let a = a * tilt.cos() + z * tilt.sin();
        let (p, q) = (a * to.cos() - b * to.sin(), a * to.sin() + b * to.cos());
        let delay = (FRAC_PI_2 * thickness / tilt.cos() * (p * p + q * q)).sin();
        (0..setup.angles).map(move |i| delay * (2.0 * (PI * i as f64 / setup.angles as f64 + setup.offset - q.atan2(p))).sin())
    }).collect()
}
/// The weighted error in the words of the paper: one residual per image.
fn error(setup: &Setup, images: &[f32], fibre: (f64, f64, f64)) -> f64 {
    let (n, model) = (setup.angles, signal(setup, fibre.0, fibre.1, fibre.2));
    images.chunks(n).zip(model.chunks(n)).map(|(images, model)| {
        let mean = images.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        images.iter().zip(model).map(|(&v, m)| {
            let v = f64::from(v);
            (v / mean - 1.0 - m).powi(2) / (setup.gain * (v / (mean * mean) + v * v / (mean.powi(3) * n as f64)))
        }).sum::<f64>()
    }).sum()
}
fn between(a: &Fibre, b: [f64; 3]) -> f64 {
    let a = axis(a.direction.into(), a.inclination.into());
    let cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    cross.iter().map(|v| v * v).sum::<f64>().sqrt().asin()
}
/// Images one after the other from one row of images per pixel.
fn turned(pixels: &[Vec<f32>]) -> Vec<f32> { (0..pixels[0].len()).flat_map(|i| pixels.iter().map(move |p| p[i])).collect() }
fn noisy(setup: &Setup, light: f64, fibre: (f64, f64, f64), random: &mut Random) -> Vec<f32> {
    signal(setup, fibre.0, fibre.1, fibre.2).iter().map(|s| {
        let v = light * (1.0 + s);
        (v + (setup.gain * v).sqrt() * random.normal()).max(5.0) as f32
    }).collect()
}

#[test]
fn clean_signals_give_back_the_fibre() {
    for (angles, offset, tilt) in [(18, 0.0, 5.5f64), (9, 0.3, 5.0)] {
        let setup = Setup { offset, ..Setup::five(tilt.to_radians(), angles, 3.0) };
        let mut fibres = Vec::new();
        for d in 0..12 { for i in -8..=8 { for t in [0.05, 0.3, 0.7, 0.95] { fibres.push((d as f64 * PI / 12.0 + 0.01, f64::from(i) * 0.19, t)) } } }
        let images: Vec<Vec<f32>> = fibres.iter().map(|f| signal(&setup, f.0, f.1, f.2).iter().map(|s| (1000.0 * (1.0 + s)) as f32).collect()).collect();
        for (found, f) in fit(&setup, &turned(&images)).iter().zip(&fibres) {
            assert!(between(found, axis(f.0, f.1)) < 2e-3 && (f64::from(found.thickness) - f.2).abs() < 3e-3, "{found:?} should be {f:?}");
            assert!(found.deviation < 1e-4 && found.pixels == 1.0);
        }
    }
}

#[test]
fn single_clean_pixels_are_fitted_as_well_without_neighbours() {
    // Learning the parts one after the other must not lose what the pixel shows: upright fibres, those along 0 degrees, wide tilts.
    for tilts in [Setup::five(3.9f64.to_radians(), 9, 1.6).tilts, vec![(0.0, 0.0), (0.85, 0.0), (0.85, 1.2)]] {
        let setup = Setup { tilts, ..Setup::five(0.1, 9, 1.6) };
        for direction in [0.0, 0.5, 1.6, 2.9, PI - 1e-7] { for i in -8..=8 { for thickness in [0.05, 0.3, 0.9] {
            let slope = f64::from(i) * PI / 16.0;
            let images: Vec<f32> = signal(&setup, direction, slope, thickness).iter().map(|s| (1500.0 * (1.0 + s)) as f32).collect();
            let found = &fit_shared(&setup, &images, 1, 7)[0];
            assert!(between(found, axis(direction, slope)) < 5e-3 && (f64::from(found.thickness) - thickness).abs() < 5e-3, "{found:?} should be {direction}, {slope}, {thickness}");
            assert!((0.0..std::f32::consts::PI).contains(&found.direction));
        } } }
    }
}

#[test]
fn noisy_signals_give_the_least_error() {
    let setup = Setup::five(5.5f64.to_radians(), 18, 3.0);
    let mut random = Random(7);
    let fibres: Vec<_> = (0..300).map(|_| (random.unit() * PI, (2.0 * random.unit() - 1.0).asin(), 0.05 + 0.85 * random.unit())).collect();
    let images: Vec<Vec<f32>> = fibres.iter().map(|&f| noisy(&setup, 1250.0, f, &mut random)).collect();
    let found = fit(&setup, &turned(&images));
    for ((found, images), truth) in found.iter().zip(&images).zip(&fibres) {
        let best = (f64::from(found.direction), f64::from(found.inclination), f64::from(found.thickness));
        let least = error(&setup, images, best);
        assert!((least / f64::from(found.deviation) - 1.0).abs() < 1e-5, "reduced error {} is not the full error {least}", found.deviation);
        assert!(least <= error(&setup, images, *truth) * (1.0 + 1e-6));
        for _ in 0..60 {
            let step = 10f64.powf(-4.0 * random.unit());
            let other = (best.0 + step * random.normal(), best.1 + step * random.normal(), (best.2 + step * random.normal()).clamp(0.0, 1.0));
            assert!(least <= error(&setup, images, other) * (1.0 + 1e-5), "{other:?} is better than {found:?}");
        }
    }
    // A pixel gets the same bits wherever it lies, so the split between threads cannot matter. Integers work too.
    for i in [0, 7, 123, 299] { assert_eq!(fit(&setup, &images[i])[0], found[i]) }
    let whole: Vec<u16> = turned(&images).iter().map(|&v| v as u16).collect();
    assert_eq!(fit(&setup, &whole), fit(&setup, &whole.iter().map(|&v| f32::from(v)).collect::<Vec<_>>()));
}

#[test]
fn error_bars_match_the_scatter() {
    let mut random = Random(3);
    for (angles, tilt) in [(18, 5.5f64), (9, 5.0)] { for (direction, inclination) in [(0.6, 0.35), (2.3, -0.9)] {
        let setup = Setup::five(tilt.to_radians(), angles, 3.0);
        let images: Vec<Vec<f32>> = (0..20_000).map(|_| noisy(&setup, 1250.0, (direction, inclination, 0.6), &mut random)).collect();
        let found = fit(&setup, &turned(&images));
        let part = |value: &dyn Fn(&Fibre) -> f64| { let mut v: Vec<f64> = found.iter().map(value).collect(); v.sort_by(f64::total_cmp); (v[3173], v[10_000], v[16_827]) };
        for (name, value, bar) in [
            ("direction", (|f| f.direction) as fn(&Fibre) -> f32, (|f| f.direction_error) as fn(&Fibre) -> f32),
            ("inclination", |f| f.inclination, |f| f.inclination_error), ("thickness", |f| f.thickness, |f| f.thickness_error),
        ] {
            let ((low, _, high), (_, bar, _)) = (part(&|f| value(f).into()), part(&|f| bar(f).into()));
            assert!((bar / ((high - low) / 2.0) - 1.0).abs() < 0.05, "{name} at {direction} {inclination}, {angles} angles: bar {bar}, scatter {}", (high - low) / 2.0);
        }
    } }
}

#[test]
fn neighbours_sharpen_the_fit_but_not_across_a_border() {
    let setup = Setup::five(5.5f64.to_radians(), 9, 3.0);
    let (rows, columns, mut random) = (30, 45, Random(11));
    let truth = |i: usize| if i % columns < 20 { (0.5, 0.3, 0.6) } else { (1.4, -0.4, 0.4) };
    let mut images: Vec<Vec<f32>> = (0..rows * columns).map(|i| noisy(&setup, 1250.0, truth(i), &mut random)).collect();
    images[5 * columns + 7] = vec![0.0; 45];
    let images = turned(&images);
    let mean = |f: &[Fibre], on: &dyn Fn(usize) -> bool| {
        let e: Vec<f64> = f.iter().enumerate().filter(|&(i, f)| on(i) && !f.direction.is_nan()).map(|(i, f)| between(f, axis(truth(i).0, truth(i).1))).collect();
        e.iter().sum::<f64>() / e.len() as f64
    };
    let (alone, together) = (fit(&setup, &images), fit_together(&setup, &images, columns, 2, 7.8));
    assert!(mean(&together, &|_| true) < 0.35 * mean(&alone, &|_| true));
    assert!(mean(&together, &|i| (19..21).contains(&(i % columns))) < 0.5 * mean(&alone, &|_| true));
    assert!(together.iter().enumerate().all(|(i, f)| i % columns != 19 || f.pixels <= 13.0), "no pixel from the other side");
    let dark = together[5 * columns + 7];
    assert!(dark.direction.is_nan() && dark.pixels == 0.0 && alone[5 * columns + 7].direction.is_nan());
    // With no neighbour allowed, it is the fit of every pixel on its own, up to the stored precision.
    for (a, b) in fit_together(&setup, &images, columns, 1, -1.0).iter().zip(&alone).filter(|(_, b)| b.pixels > 0.0) {
        assert!(a.pixels == 1.0 && (a.deviation / b.deviation - 1.0).abs() < 1e-4, "{a:?} {b:?}");
    }
}

#[test]
fn thin_stripes_survive_their_neighbours() {
    // Every 16 columns a stripe of 3 slopes the other way. One pixel alone hardly tells the two apart.
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    let (columns, mut random) = (96, Random(23));
    let truth = |i: usize| (0.6, if i % columns % 16 < 3 { -0.35 } else { 0.35 }, 0.25);
    let images: Vec<Vec<f32>> = (0..64 * columns).map(|i| noisy(&setup, 1500.0, truth(i), &mut random)).collect();
    for limit in [7.8, 20.0] {
        let found = fit_together(&setup, &turned(&images), columns, 3, limit);
        let stripe: Vec<_> = found.iter().enumerate().filter(|(i, _)| i % columns % 16 < 3).map(|(_, f)| f).collect();
        let wrong = stripe.iter().filter(|f| f.inclination > 0.0).count() as f64 / stripe.len() as f64;
        let off = stripe.iter().map(|f| between(f, axis(0.6, -0.35))).sum::<f64>() / stripe.len() as f64;
        assert!(wrong < 0.05 && off < 0.1, "{wrong} of the stripe slopes the wrong way, {off} radians off, limit {limit}");
    }
}

#[test]
fn fibres_that_turn_slowly_are_better_together() {
    // One turn in 60 pixels. The larger limit takes more of the neighbours and comes closer to the truth.
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    let (columns, mut random) = (90, Random(37));
    let truth = |i: usize| (1.5 + 0.8 * ((i % columns) as f64 / 9.5).sin(), 0.5 * ((i / columns) as f64 / 9.5).cos(), 0.3);
    let images = turned(&(0..60 * columns).map(|i| noisy(&setup, 1500.0, truth(i), &mut random)).collect::<Vec<_>>());
    let off = |limit: f64| fit_together(&setup, &images, columns, 4, limit).iter().enumerate().map(|(i, f)| between(f, axis(truth(i).0, truth(i).1))).sum::<f64>() / images.len() as f64 * 45.0;
    let (strict, wide) = (off(7.8), off(20.0));
    assert!(wide < 0.9 * strict, "{wide} instead of {strict} radians off");
}

/// Mean angle to the truth in radians, and the share of pixels whose slope is within two error bars of it.
fn quality(found: &[Fibre], truth: &dyn Fn(usize) -> (f64, f64, f64)) -> (f64, f64) {
    let n = found.len() as f64;
    let off = found.iter().enumerate().map(|(i, f)| between(f, axis(truth(i).0, truth(i).1))).sum::<f64>();
    let hit = found.iter().enumerate().filter(|&(i, f)| {
        let t = truth(i);
        let side = if (f64::from(f.direction) - t.0).cos() < 0.0 { -1.0 } else { 1.0 };
        (side * f64::from(f.inclination) - t.1).abs() < 2.0 * f64::from(f.inclination_error)
    }).count();
    (off / n, hit as f64 / n)
}

#[test]
fn slopes_are_shared_by_fibres_of_other_directions() {
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    let (n, mut random) = (64, Random(43));
    let directions: Vec<f64> = (0..n * n).map(|_| 1.5 + 0.35 * random.normal()).collect();
    let truth = |i: usize| (directions[i], 0.45 * ((i % n) as f64 / 14.0).sin(), 0.3);
    let images = turned(&(0..n * n).map(|i| noisy(&setup, 1500.0, truth(i), &mut random)).collect::<Vec<_>>());
    let [alone, together, shared] = [fit(&setup, &images), fit_together(&setup, &images, n, 5, 20.0), fit_shared(&setup, &images, n, 7)].map(|f| quality(&f, &truth));
    assert!(shared.0 < 0.6 * together.0 && shared.0 < 0.35 * alone.0 && shared.1 > 0.9, "{shared:?} shared, {together:?} together, {alone:?} alone");
    // Fibres that stand upright have no direction, but they still agree.
    for (slope, thickness) in [(FRAC_PI_2, 0.3), (1.3, 0.5), (0.0, 0.1)] {
        let images = turned(&(0..n * n).map(|_| noisy(&setup, 1500.0, (0.7, slope, thickness), &mut random)).collect::<Vec<_>>());
        let [alone, shared] = [fit(&setup, &images), fit_shared(&setup, &images, n, 7)].map(|f| quality(&f, &|_| (0.7, slope, thickness)).0);
        assert!(shared < 0.25 * alone, "slope {slope}: {shared} shared, {alone} alone");
    }
    // Every 16 columns a stripe of 3 slopes the other way.
    let truth = |i: usize| (0.6, if i % n % 16 < 3 { -0.35 } else { 0.35 }, 0.4);
    let images = turned(&(0..n * n).map(|i| noisy(&setup, 1500.0, truth(i), &mut random)).collect::<Vec<_>>());
    let found = fit_shared(&setup, &images, n, 7);
    let wrong = found.iter().enumerate().filter(|&(i, f)| f64::from(f.inclination) * truth(i).1 < 0.0).count();
    assert!(wrong < n * n / 200, "{wrong} pixels slope the wrong way");
}

#[test]
fn common_noise_does_not_pass_for_certainty() {
    // Every pixel takes a part of its noise from its neighbours, as after a move by a fraction of a pixel.
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    let (n, mut random, fibre) = (72, Random(53), (0.6, 0.4, 0.3));
    let images = turned(&(0..n * n).map(|_| noisy(&setup, 1500.0, fibre, &mut random)).collect::<Vec<_>>());
    let blurred: Vec<f32> = images.chunks(n * n).flat_map(|image| {
        let mean = image.iter().sum::<f32>() / image.len() as f32;
        (0..n * n).map(move |i| {
            let near = |y: usize, x: usize| image[(i / n + y) % n * n + (i % n + x) % n] - mean;
            // The variance stays the same: the squares of the weights add up to 1.
            mean + [[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]].iter().enumerate().flat_map(|(y, w)| w.iter().enumerate().map(move |(x, w)| w * near(y, x))).sum::<f32>() / 1.5
        })
    }).collect();
    for (images, kind) in [(&images, "own"), (&blurred, "common")] {
        let (off, hit) = quality(&fit_shared(&setup, images, n, 5), &|_| fibre);
        assert!(hit > 0.88, "{kind} noise: {hit} within two error bars, {off} radians off");
    }
}

#[test]
fn pixels_without_data_leave_their_neighbours_alone() {
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    let (n, mut random) = (24, Random(29));
    let images = turned(&(0..n * n).map(|_| noisy(&setup, 1500.0, (0.6, 0.4, 0.5), &mut random)).collect::<Vec<_>>());
    let with = |value: f32| { let mut v = images.clone(); v[11 * n * n + 12 * n + 12] = value; for a in 9..18 { if value == 0.0 { v[a * n * n + 12 * n + 12] = 0.0 } } fit_together(&setup, &v, n, 3, 7.8) };
    let black = with(0.0);
    for value in [f32::NAN, f32::INFINITY] {
        for (i, (a, b)) in with(value).iter().zip(&black).enumerate() {
            if i == 12 * n + 12 { assert!(a.direction.is_nan() && a.pixels == 0.0) } else { assert!(a == b && a.inclination_error > 0.0 && (a.inclination - 0.4).abs() < 0.1, "pixel {i}: {a:?}") }
        }
    }
    for value in [0.0, f32::NAN, f32::INFINITY] {
        let mut images = images.clone();
        for a in 9..18 { images[a * n * n + 12 * n + 12] = value }
        for (i, f) in fit_shared(&setup, &images, n, 3).iter().enumerate() {
            if i == 12 * n + 12 { assert!(f.direction.is_nan() && f.pixels == 0.0) } else { assert!(f.inclination_error > 0.0 && f.pixels >= 1.0 && (f.inclination - 0.4).abs() < 0.12, "pixel {i}: {f:?}") }
        }
    }
    // What a pixel without data shows in the other views changes nothing. One absurd value stays where it is.
    let row = |value: f32| { let mut v = images.clone(); for a in 0..18 { for c in 0..n { v[a * n * n + c] = if a < 9 { 0.0 } else if a == 9 { value } else { v[a * n * n + c] } } } fit_shared(&setup, &v, n, 3) };
    assert_eq!(row(1500.0)[n..], row(65535.0)[n..]);
    for all in [false, true] {
        let mut images = images.clone();
        for a in 0..if all { 45 } else { 1 } { images[a * n * n + 12 * n + 12] = f32::MAX }
        for (i, f) in fit_shared(&setup, &images, n, 3).iter().enumerate().filter(|&(i, _)| i != 12 * n + 12) { assert!(f.inclination_error > 0.0 && (f.inclination - 0.4).abs() < 0.12, "pixel {i}: {f:?}") }
    }
    assert!(fit_shared(&setup, &vec![0.0f32; 45 * 12], 4, 7).iter().all(|f| f.direction.is_nan()));
    // Any shape will do, and integers. A pixel without neighbours is only a pixel.
    for (rows, columns) in [(1, 1), (1, 9), (17, 1), (2, 3)] {
        let images: Vec<Vec<f32>> = (0..rows * columns).map(|_| noisy(&setup, 1500.0, (0.6, 0.4, 0.5), &mut random).iter().map(|v| v.round()).collect()).collect();
        let found = fit_shared(&setup, &turned(&images), columns, 7);
        assert!(found.iter().all(|f| f.inclination.is_finite() && f.inclination_error > 0.0));
        assert_eq!(found, fit_shared(&setup, &turned(&images).iter().map(|&v| v as u16).collect::<Vec<_>>(), columns, 7));
        if rows * columns == 1 { assert!(between(&found[0], axis(fit(&setup, &images[0])[0].direction.into(), fit(&setup, &images[0])[0].inclination.into())) < 0.01, "{found:?}") }
    }
}

#[test]
fn even_images_stay_even_and_still() {
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    for (rows, columns) in [(1, 1), (1, 8), (9, 1), (4, 4), (20, 30)] { for light in [5.0f32, 1500.0, 60000.0, 1e22] {
        let images = vec![light; 45 * rows * columns];
        for (i, v) in upright(&setup, &images, columns, false, 3).iter().enumerate() { assert!((v / light - 1.0).abs() < 1e-5, "{rows} by {columns} pixels, light {light}: {v} at {i}") }
    } }
    // Views of different brightness that lie right. A black rim does not disturb them.
    let (n, mut random) = (128, Random(31));
    let pattern = Pattern::new(&mut random, 0.2);
    let views: Vec<f32> = [1.0, 0.955, 0.985, 1.015, 1.045].iter().flat_map(|light| (0..n * n).map(move |i| (i, light))).map(|(i, light)| {
        let (y, x) = (i / n, i % n);
        if y.min(x) < 12 { 0.01 * random.unit() as f32 } else { (1500.0 * light * (1.0 + 0.01 * pattern.at(y as f64, x as f64))) as f32 }
    }).collect();
    let (maps, error) = align(&views, n, [STAY; 5], false);
    for map in maps { let at = map.map(|m| m[0] * 70.0 + m[1] * 70.0 + m[2] - 70.0); assert!(at.iter().all(|v| v.abs() < 0.03), "{at:?} away") }
    assert!(error < 0.03, "{error}");
    // Without structure along the rows, in a narrow band only, or with a part that moved on its own, the error says so.
    let (n, mut random) = (192, Random(47));
    let pattern = Pattern::new(&mut random, 0.2);
    let mut expect = |light: &dyn Fn(usize, f64, f64) -> f64| {
        let views: Vec<f32> = (0..5 * n * n).map(|i| (light(i / (n * n), (i / n % n) as f64, (i % n) as f64) * 1500.0 + 13.0 * random.normal()) as f32).collect();
        align(&views, n, [STAY; 5], false).1
    };
    assert_eq!(expect(&|_, y, _| 1.0 + 0.1 * pattern.at(y, 0.0)), f64::INFINITY);
    assert_eq!(expect(&|_, y, x| if (x - 96.0).abs() < 22.0 { 1.0 + 0.1 * pattern.at(y, x) } else { 0.0 }), f64::INFINITY);
    let torn = expect(&|q, y, x| 1.0 + 0.1 * if q > 0 && x > 144.0 { pattern.at(y + 1.0, x + 1.0) } else { pattern.at(y, x) });
    let whole = expect(&|_, y, x| 1.0 + 0.1 * pattern.at(y, x));
    assert!(whole < 0.06 && torn > 0.2, "{whole} whole, {torn} torn");
    // Nothing to see: nothing is moved, and the result says so.
    assert_eq!(align(&vec![1.0; 5 * n * n], n, [STAY; 5], false), ([STAY; 5], f64::INFINITY));
}

/// A smooth random pattern between about -1 and 1, at any place.
struct Pattern(Vec<[f64; 4]>);
impl Pattern {
    fn new(random: &mut Random, finest: f64) -> Self { Self((0..14).map(|_| [finest * random.normal(), finest * random.normal(), 2.0 * PI * random.unit(), 0.35]).collect()) }
    fn at(&self, y: f64, x: f64) -> f64 { self.0.iter().map(|w| w[3] * (w[0] * y + w[1] * x + w[2]).sin()).sum() }
}
/// Five views of two thin layers above each other, without noise. Slanted light meets them `way` pixels apart. `maps`
/// say where in the tissue a pixel of a view lies.
fn layers(setup: &Setup, n: usize, way: f64, maps: &[Map; 5], down: bool) -> (Vec<f32>, impl Fn(usize) -> [(f64, f64, f64); 2]) {
    let mut random = Random(41);
    let parts: Vec<[Pattern; 3]> = (0..2).map(|_| [0.12, 0.05, 0.05].map(|finest| Pattern::new(&mut random, finest))).collect();
    let layer = move |k: usize, y: f64, x: f64| (0.8 + 0.15 * parts[k][1].at(y, x), 0.3 + 0.1 * parts[k][2].at(y, x), 0.2 + 0.08 * parts[k][0].at(y, x));
    let mut images = vec![0.0; 5 * setup.angles * n * n];
    for (q, &(_, to)) in setup.tilts.iter().enumerate() { for i in 0..n * n {
        let [y, x] = maps[q].map(|m| m[0] * (i / n) as f64 + m[1] * (i % n) as f64 + m[2]);
        let mut sum = vec![0.0; setup.angles];
        let mut thick = 0.0;
        for (k, side) in [-0.5, 0.5].into_iter().enumerate() {
            let far = if q == 0 { 0.0 } else { side * way };
            let f = layer(k, y + far * to.sin() * if down { -1.0 } else { 1.0 }, x + far * to.cos());
            thick += f.2;
            // Weak layers: their signals add up.
            for (s, v) in sum.iter_mut().zip(&signal(setup, f.0, f.1, f.2)[q * setup.angles..]) { *s += v }
        }
        for (a, s) in sum.iter().enumerate() { images[(q * setup.angles + a) * n * n + i] = (4000.0 * (-1.5 * thick).exp() * (1.0 + s)) as f32 }
    } }
    (images, move |i| [0, 1].map(|k| layer(k, (i / n) as f64, (i % n) as f64)))
}

#[test]
fn slanted_light_goes_upright() {
    let setup = Setup::five(3.9f64.to_radians(), 9, 1.6);
    let n = 72;
    let error = |images: &[f32], truth: &dyn Fn(usize) -> [(f64, f64, f64); 2]| {
        let found = fit(&setup, images);
        let inner: Vec<usize> = (0..n * n).filter(|i| (8..n - 8).contains(&(i / n)) && (8..n - 8).contains(&(i % n))).collect();
        inner.iter().map(|&i| {
            // The main axis of both layers, nearly parallel: the mean weighted with their thickness.
            let (a, b) = (truth(i)[0], truth(i)[1]);
            let (p, q) = (axis(a.0, a.1), axis(b.0, b.1));
            let v = [0, 1, 2].map(|k: usize| a.2 * p[k] + b.2 * q[k]);
            let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
            between(&found[i], v.map(|v| v / size))
        }).sum::<f64>() / inner.len() as f64
    };
    let (straight, truth) = layers(&setup, n, 0.0, &[STAY; 5], false);
    let (slanted, _) = layers(&setup, n, 2.2, &[STAY; 5], false);
    let (before, after, best) = (error(&slanted, &truth), error(&upright(&setup, &slanted, n, false, 1), &truth), error(&straight, &truth));
    assert!(before > 3.0 * best && after < best + 0.3 * (before - best), "error {before} before, {after} after, {best} without the way");
    let calm = error(&upright(&setup, &straight, n, false, 1), &truth);
    assert!(calm < best + 0.05 * (before - best), "error {calm} instead of {best} where there is nothing to do");
    // Rows from bottom to top.
    let (turned, truth) = layers(&setup, n, 2.2, &[STAY; 5], true);
    let (right, wrong) = (error(&upright(&setup, &turned, n, true, 1), &truth), error(&upright(&setup, &turned, n, false, 1), &truth));
    let before = error(&turned, &truth);
    assert!(right < best + 0.4 * (before - best) && wrong > 1.5 * right, "error {before} before, {right} after, {wrong} the wrong way up");
    // Damaged pixels stay as they are and do not reach far. The flat view never changes.
    let mut damaged = slanted.clone();
    for a in 0..9 { damaged[(9 + a) * n * n + 30 * n + 30] = 0.0 }
    damaged[20 * n * n + 50 * n + 10] = f32::NAN;
    let (clean, seen) = (upright(&setup, &slanted, n, false, 1), upright(&setup, &damaged, n, false, 1));
    assert_eq!(seen[..9 * n * n], slanted[..9 * n * n]);
    // Farther off, less changes than a tenth of the camera noise.
    for (i, (a, b)) in clean.iter().zip(&seen).enumerate() {
        let (y, x) = (i / n % n, i % n);
        let near = |r: usize, c: usize| y.abs_diff(r).max(x.abs_diff(c)) < 20;
        if (y, x) == (30, 30) || (y, x) == (50, 10) { assert!(b.to_bits() == damaged[i].to_bits()) } else { assert!(b.is_finite() && (near(30, 30) || near(50, 10) || (a / b - 1.0).abs() < 2e-3), "{y} {x}: {a} {b}") }
    }
    let mut missing = slanted.clone();
    missing[9 * n * n..18 * n * n].fill(0.0);
    assert_eq!(upright(&setup, &missing, n, false, 1), missing);
}

#[test]
fn views_align_in_spite_of_slanted_light() {
    let setup = Setup::five(3.9f64.to_radians(), 3, 1.6);
    let n = 200;
    let maps: [Map; 5] = [STAY, [[1.0003, -2e-4, 1.3], [1e-4, 0.9998, -0.7]], [[0.9999, 3e-4, -2.1], [-3e-4, 1.0002, 0.4]], [[1.0, 1e-4, 0.2], [2e-4, 1.0001, 3.2]], [[1.0002, 0.0, -0.9], [0.0, 0.9999, -1.6]]];
    for down in [false, true] {
        let (images, _) = layers(&setup, n, 2.2, &maps, down);
        let views: Vec<f32> = images.chunks(3 * n * n).flat_map(|v| (0..n * n).map(|i| (v[i] + v[n * n + i] + v[2 * n * n + i]) / 3.0)).collect();
        let (found, error) = align(&views, n, [STAY; 5], down);
        assert!(found[0] == STAY && error < 0.05, "{error}");
        // `found` leads from the flat view to a tilted one and `maps` from there into the tissue: together they do nothing,
        // but for a common way outwards.
        let mut left = [[0.0; 2]; 5];
        let (y, x) = (110.0, 80.0);
        for q in 1..5 {
            let at = found[q].map(|m| m[0] * y + m[1] * x + m[2]);
            left[q] = [0, 1].map(|k: usize| maps[q][k][0] * at[0] + maps[q][k][1] * at[1] + maps[q][k][2] - [y, x][k]);
        }
        let side = if down { -1.0 } else { 1.0 };
        let out = (left[1][1] - left[3][1] + side * (left[2][0] - left[4][0])) / 4.0;
        assert!(out.abs() < 0.5, "{out} pixels outwards");
        for (q, to) in [(1, [0.0, out]), (2, [side * out, 0.0]), (3, [0.0, -out]), (4, [-side * out, 0.0])] {
            assert!((0..2).all(|k| (left[q][k] - to[k]).abs() < 0.03), "view {q} is {:?} off, of which {to:?} outwards", left[q]);
        }
    }
}

#[test]
fn distributions_follow_the_harmonics() {
    // For a single axis the squares of a band's coefficients add up to (2 l + 1) / (4 pi).
    let mut random = Random(5);
    for _ in 0..50 {
        let (d, i) = ((random.unit() * 7.0) as f32, ((2.0 * random.unit() - 1.0).asin()) as f32);
        let c = distributions([1; 3], [1; 3], &[d], &[i], None, 32);
        let mut first = 0;
        for band in (0..=32).step_by(2) {
            let sum: f64 = c[first..][..2 * band + 1].iter().map(|&c| f64::from(c).powi(2)).sum();
            assert!((sum * 4.0 * PI / (2 * band + 1) as f64 - 1.0).abs() < 1e-5, "band {band}: {sum}");
            first += 2 * band + 1;
        }
        assert_eq!(first, coefficients(32));
        // Band 2 written out, in fastPLI's order and signs.
        let [x, y, z] = axis(d.into(), i.into());
        let k = (15.0 / (4.0 * PI)).sqrt();
        for (c, want) in c[1..6].iter().zip([k * x * y, -k * y * z, (5.0 / (16.0 * PI)).sqrt() * (3.0 * z * z - 1.0), -k * x * z, k / 2.0 * (x * x - y * y)]) {
            assert!((f64::from(*c) - want).abs() < 1e-6, "{c} should be {want}");
        }
    }
    // Blocks, masks and incomplete blocks: the same as averaging pixel by pixel.
    let (shape, block) = ([3, 7, 11], [2, 3, 4]);
    let n = shape.iter().product();
    let d: Vec<f32> = (0..n).map(|_| (random.unit() * PI) as f32).collect();
    let mut i: Vec<f32> = (0..n).map(|_| ((random.unit() - 0.5) * PI) as f32).collect();
    let mask: Vec<bool> = (0..n).map(|p| random.unit() > 0.3 && p % 77 / 11 / 3 != 2).collect();
    i[0] = f32::NAN;
    let found = distributions(shape, block, &d, &i, Some(&mask), 6);
    assert_eq!(found.len(), 2 * 3 * 3 * 28);
    for (b, found) in found.chunks(28).enumerate() {
        let (mut sum, mut count) = ([0.0; 28], 0);
        for p in (0..n).filter(|&p| mask[p] && i[p].is_finite() && (p / 77 / 2 * 3 + p / 11 % 7 / 3) * 3 + p % 11 / 4 == b) {
            for (s, c) in sum.iter_mut().zip(distributions([1; 3], [1; 3], &d[p..=p], &i[p..=p], None, 6)) { *s += f64::from(c) }
            count += 1;
        }
        for (f, s) in found.iter().zip(sum) { assert!((f64::from(*f) - s / f64::max(count.into(), 1.0)).abs() < 1e-6) }
    }
}

#[test]
fn counts_are_drawn_like_pixels() {
    let mut random = Random(9);
    // Masked background (exactly 0), a strong peak of weak signals and a long tail.
    let image: Vec<f32> = (0..300_000).map(|i| if i % 4 == 0 { 0.0 } else if i % 4 == 1 { (0.05 - 0.4 * random.unit().max(1e-9).ln()).min(1.0) as f32 } else { (0.04 + 0.012 * random.normal()).abs() as f32 }).collect();
    let counts = Counts::of(&image);
    assert_eq!((counts.total(), counts.low), (300_000, 0.0));
    let threshold = retardation_threshold(&counts);
    assert!(threshold > 0.05 && threshold < 0.15, "{threshold}");
    let first = bootstrap(&counts, 0.25, 400, 1, |c| { assert!(c.total() == 75_000 || c.total() == 300_000); retardation_threshold(c) });
    // Drawing pixels one by one, as PLImig does, gives thresholds of the same mean and spread.
    let drawn = std::sync::Mutex::new(Vec::new());
    bootstrap(&counts, 0.25, 400, 1, |c| { let t = retardation_threshold(c); drawn.lock().unwrap().push((t, c.low, c.high)); t });
    let pixels: Vec<_> = (0..400).map(|_| { let c = Counts::of(&(0..75_000).map(|_| image[(random.unit() * 3e5) as usize]).collect::<Vec<_>>()); (retardation_threshold(&c), c.low, c.high) }).collect();
    let spread = |v: &[(f64, f64, f64)]| { let n = v.len() as f64; let mean = v.iter().map(|t| t.0).sum::<f64>() / n; (mean, (v.iter().map(|t| (t.0 - mean).powi(2)).sum::<f64>() / n).sqrt()) };
    let (a, b) = (spread(&drawn.into_inner().unwrap()[1..]), spread(&pixels));
    assert!((a.0 - b.0).abs() < 4.0 * b.1 / 200f64.sqrt() && (a.1 / b.1 - 1.0).abs() < 0.25, "{a:?} {b:?}");
    assert_eq!(first, bootstrap(&counts, 0.25, 400, 1, retardation_threshold));
    assert!(first.value == threshold && first.above >= threshold && first.below <= threshold && first.below > 0.5 * threshold);
    // Transmittance: dark fibres at 0.3, tissue at 0.6, glass at 0.93.
    let image: Vec<f32> = (0..300_000).map(|i| ([0.3, 0.6, 0.6, 0.93][i % 4] + [0.05, 0.05, 0.05, 0.005][i % 4] * random.normal()) as f32).collect();
    let threshold = transmittance_threshold(&Counts::of(&image), 0.28, 0.9);
    assert!(threshold > 0.28 && threshold < 0.6, "{threshold}");
    // Images without contrast, with few pixels or with values that are not numbers must not crash.
    assert_eq!(Counts::of(&[0.5; 10]).total(), 0);
    for image in [vec![], vec![0.5; 10], vec![0.0, 1.0], vec![f32::NAN, 0.2, f32::INFINITY, 0.3, -1.0], (0..50).map(|i| (i * i % 17) as f32).collect()] {
        let counts = Counts::of(&image);
        for part in [0.01, 1.0] {
            bootstrap(&counts, part, 50, 3, retardation_threshold);
            bootstrap(&counts, part, 50, 3, |c| transmittance_threshold(c, 0.2, 0.8));
        }
    }
}

#[test]
fn steep_fibres_in_weak_tissue_survive_upright() {
    // They show little of their part in the plane. A slope read from single pixels is lost, and passes for a shift.
    let (setup, n, fibre) = (Setup::five(3.9f64.to_radians(), 9, 1.6), 96, (0.8, 80f64.to_radians(), 0.1));
    let inner = |i: &usize| (16..n - 16).contains(&(i / n)) && (16..n - 16).contains(&(i % n));
    let error = |images: &[f32]| { let found = fit_shared(&setup, images, n, 7); (0..n * n).filter(inner).map(|i| between(&found[i], axis(fibre.0, fibre.1))).sum::<f64>().to_degrees() };
    let (mut before, mut after) = (0.0, 0.0);
    for seed in 5..9 {
        let mut random = Random(seed);
        let images = turned(&(0..n * n).map(|_| noisy(&setup, 1000.0, fibre, &mut random)).collect::<Vec<_>>());
        (before, after) = (before + error(&images), after + error(&upright(&setup, &images, n, false, 1)));
    }
    assert!(after < 0.7 * before, "{after} is not below 0.7 * {before}");
}

#[test]
fn wrong_input_is_refused() {
    let refused = |f: &dyn Fn()| assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
    let setup = Setup::five(0.1, 9, 3.0);
    assert!(fit::<f32>(&setup, &[]).is_empty() && fit_together::<f32>(&setup, &[], 4, 2, 7.8).is_empty());
    refused(&|| { fit(&setup, &[1.0f32; 46]); });
    refused(&|| { fit::<f32>(&Setup { angles: 1 << 40, ..setup.clone() }, &[]); });
    refused(&|| { fit(&Setup { tilts: vec![(0.0, 0.0)], ..setup.clone() }, &[1.0f32; 9]); });
    refused(&|| { fit(&Setup { tilts: vec![(0.1, 0.0), (0.0, 0.0)], ..setup.clone() }, &[1.0f32; 18]); });
    refused(&|| { fit_together(&setup, &[1.0f32; 45 * 6], 4, 1, 7.8); });
    assert!(upright::<f32>(&setup, &[], 4, false, 1).is_empty() && fit_shared::<f32>(&setup, &[], 4, 7).is_empty());
    refused(&|| { fit_shared(&setup, &[1.0f32; 45 * 6], 4, 7); });
    for radius in [0, 51] { refused(&|| { fit_shared(&setup, &[1.0f32; 45], 1, radius); }) }
    refused(&|| { upright(&setup, &[1.0f32; 45 * 6], 4, false, 1); });
    refused(&|| { upright(&setup, &[1.0f32; 45], 1, false, 51); });
    for offset in [f64::NAN, f64::INFINITY] { refused(&|| { upright(&Setup { offset, ..setup.clone() }, &[1.0f32; 45], 1, false, 1); }) }
    refused(&|| { upright(&Setup::five(3.9, 9, 3.0), &[1.0f32; 45], 1, false, 1); }); // degrees instead of radians
    refused(&|| { upright(&Setup { tilts: vec![(0.0, 0.0), (0.1, 0.0), (0.1, PI)], ..setup.clone() }, &[1.0f32; 27 * 4], 2, false, 1); });
    refused(&|| { align(&[1.0; 5 * 64 * 64], 64, [STAY; 5], false); });
    refused(&|| { align(&[1.0; 5 * 128 * 128], 128, [[[f64::NAN; 3]; 2]; 5], false); });
    refused(&|| { fit_together(&setup, &[1.0f32; 45], 1, 51, 7.8); });
    refused(&|| { fit_together(&setup, &[1.0f32; 45], 1, 1, f64::NAN); });
    refused(&|| { fit(&Setup { tilts: vec![(0.0, 0.0), (0.1, f64::NAN)], ..setup.clone() }, &[1.0f32; 18]); });
    refused(&|| { fit(&Setup { gain: f64::INFINITY, ..setup.clone() }, &[1.0f32; 45]); });
    refused(&|| { distributions([1, 1, 2], [1; 3], &[0.0; 2], &[0.0; 3], None, 6); });
    refused(&|| { distributions([1, 1, 2], [1; 3], &[0.0; 2], &[0.0; 2], None, 5); });
    assert!(distributions([0, 4, 4], [1; 3], &[], &[], None, 6).is_empty());
}

/// Directions so close to pi that f32 rounds them up to it are 0, and the slope then points the other way.
#[test]
fn directions_just_below_pi_stay_in_range() {
    let setup = Setup::five(0.1, 9, 1.6);
    for (k, slope) in (1..200).flat_map(|k| [(k, 0.2), (k, -0.2)]) {
        let direction = PI - 1e-9 * f64::from(k);
        let images: Vec<f64> = signal(&setup, direction, slope, 0.3).iter().map(|s| 1000.0 * (1.0 + s)).collect();
        let found = fit(&setup, &images)[0];
        let along: f64 = axis(direction, slope).iter().zip(axis(found.direction.into(), found.inclination.into())).map(|(a, b)| a * b).sum();
        assert!((0.0..PI).contains(&f64::from(found.direction)) && along.abs() > 1.0 - 1e-9, "{direction}: {found:?}");
    }
}

/// Without any retardation its thresholds are 0, and the transmittance alone decides.
#[test]
fn thresholds_of_zero_still_give_a_probability() {
    let (t, none) = (Threshold { value: 0.4, above: 0.45, below: 0.35 }, Threshold { value: 0.0, above: 0.0, below: 0.0 });
    let mut out = [0.0; 4];
    probability(&[0.0, 0.4, 1.0, 1.0], &[0.0, 0.0, 0.0, 0.1], &t, &none, &mut out);
    assert!(out[0] > 0.98 && (out[1] - 0.5).abs() < 1e-6 && out[2] < 0.01 && out[3] == 1.0, "{out:?}");
}

/// An axis is the same half a turn further on, also when the inclination passes the upright position on the way.
#[test]
fn histograms_count_steep_axes_beyond_upright() {
    for inclination in [3.0, 2.0, 1.7, -1.7, -3.0f32] {
        let back = inclination - inclination.signum() * PI as f32;
        for direction in [0.3, 2.5] {
            let count = |i: f32| bismuth_pli::maps::histogram(&[direction], &[i], None, 36, 9);
            assert_eq!(count(inclination), count(back), "{direction} {inclination}");
        }
    }
}

#[test]
fn probability_is_plimigs_formula() {
    let (t, r) = (Threshold { value: 0.4, above: 0.45, below: 0.35 }, Threshold { value: 0.1, above: 0.12, below: 0.09 });
    let (a, b): (Vec<f32>, Vec<f32>) = (0..400).map(|i| ((i % 20) as f32 * 0.05, (i / 20) as f32 * 0.03)).unzip();
    let mut out = vec![0.0; 400];
    probability(&a, &b, &t, &r, &mut out);
    for ((&a, &b), &p) in a.iter().zip(&b).zip(&out) {
        let side = |v: f64, t: &Threshold| (v - t.value) / if v < t.value { t.below } else { t.above };
        let (x, y) = (side(a.into(), &t), side(b.into(), &r));
        let at = (3.0 * PI / 4.0 - x.atan2(y)).cos() * x.hypot(y) * 2.0;
        // erf by its integral
        let erf = (0..2000).map(|i| (-((i as f64 + 0.5) / 2000.0 * at).powi(2)).exp()).sum::<f64>() * at / 2000.0 * 2.0 / PI.sqrt();
        assert!((f64::from(p) - (1.0 - erf) / 2.0).abs() < 2e-6, "{p}");
    }
    assert!(out[19] < 1e-2 && out[19 * 20] > 0.99);
}
