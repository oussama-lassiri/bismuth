//! The section analysis and the image tools of 3D-PLI against plain versions and closed formulas.
use bismuth_pli::filter::median;
use bismuth_pli::maps::{colours, histogram, modalities, transform, unit_vectors, Between, Colours};
use bismuth_pli::section::{analyse, region, strips, Levels, Maps, Settings, GRAY, WHITE};
use std::f64::consts::PI;

struct Random(u64);
impl Random {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn sorted_median(image: &[f32], classes: Option<&[u8]>, columns: usize, radius: i64) -> Vec<f32> {
    let rows = (image.len() / columns) as i64;
    (0..image.len()).map(|i| {
        let (y, x) = ((i / columns) as i64, (i % columns) as i64);
        let mut v = Vec::new();
        for dx in -radius..radius {
            let reach = ((radius * radius - dx * dx) as f64).sqrt() as i64;
            for dy in -reach..=reach {
                let j = (y + dy).clamp(0, rows - 1) as usize * columns + (x + dx).clamp(0, columns as i64 - 1) as usize;
                if classes.is_none_or(|c| c[j] == c[i]) { v.push(image[j]) }
            }
        }
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    }).collect()
}

#[test]
fn medians_are_exact() {
    let mut random = Random(1);
    for (rows, columns, radius) in [(1, 1, 5), (1, 200, 5), (150, 1, 5), (37, 64, 5), (50, 65, 5), (40, 130, 1), (40, 130, 2), (45, 131, 9), (20, 140, 20), (3, 70, 33), (2, 66, 50)] {
        for levels in [3.0, 1e6] {
            // Large areas of one class next to fine speckles.
            let image: Vec<f32> = (0..rows * columns).map(|_| ((random.unit() * levels).floor() - 1.0) as f32).collect();
            let classes: Vec<u8> = (0..rows * columns).map(|i| if i % columns > 70 { 0 } else { (random.unit() * 3.0) as u8 * 100 }).collect();
            for classes in [None, Some(&classes[..])] {
                let mut out = vec![0.0; image.len()];
                median(&image, classes, columns, radius, &mut out);
                assert!(out == sorted_median(&image, classes, columns, radius as i64), "{rows} x {columns}, radius {radius}, classes {}", classes.is_some());
            }
        }
    }
}

struct Result { transmittance: Vec<f32>, retardation: Vec<f32>, mask: Vec<u8>, probability: Vec<f32>, inclination: Vec<f32>, saturation: Vec<u8>, fibreless: Vec<u8> }
fn fill<T>(n: usize, f: impl FnOnce(&mut Maps) -> T) -> (T, Result) {
    let (float, byte) = (vec![0.0f32; n], vec![0u8; n]);
    let mut out = Result { transmittance: float.clone(), retardation: float.clone(), mask: byte.clone(), probability: float.clone(), inclination: float, saturation: byte.clone(), fibreless: byte };
    let levels = f(&mut Maps {
        transmittance: &mut out.transmittance, retardation: &mut out.retardation, mask: &mut out.mask, probability: &mut out.probability,
        inclination: &mut out.inclination, saturation: &mut out.saturation, fibreless: &mut out.fibreless,
    });
    (levels, out)
}
fn run(t: &[f32], r: &[f32], columns: usize, set: &Settings) -> (Levels, Result) { fill(t.len(), |maps| analyse(t, r, columns, set, maps)) }
/// The results at the given pixels, as numbers.
fn at(out: &Result, pixels: impl Iterator<Item = usize>) -> Vec<[u32; 7]> {
    pixels.map(|i| [out.transmittance[i].to_bits(), out.retardation[i].to_bits(), out.probability[i].to_bits(), out.inclination[i].to_bits(), out.mask[i].into(), out.saturation[i].into(), out.fibreless[i].into()]).collect()
}

/// A disc of white matter with fibres of rising steepness, in gray matter, on a glass slide.
fn section(rows: usize, columns: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let mut random = Random(7);
    let (mut t, mut r, mut kind) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..rows * columns {
        let (y, x) = ((i / columns) as f64 / rows as f64 - 0.5, (i % columns) as f64 / columns as f64 - 0.5);
        let away = (x * x + y * y).sqrt();
        // Gray matter has weak signals with a long tail.
        let tail = -0.01 * (1.0 - random.unit()).ln();
        let (light, delay, k) = if away > 0.45 { (0.995, 0.002, 0) } else if away > 0.25 { (0.8 + 0.1 * (x * 9.0).sin(), 0.012, GRAY) } else { (0.35, 0.15 + 2.4 * (0.25 - away), WHITE) };
        t.push((light + 0.01 * (random.unit() + random.unit() - 1.0)) as f32);
        r.push((delay + if k == 0 { 0.2 * tail } else { tail }) as f32);
        kind.push(k);
    }
    (t, r, kind)
}

#[test]
fn sections_are_taken_apart() {
    let (rows, columns) = (600, 500);
    let (t, r, kind) = section(rows, columns);
    let (levels, out) = run(&t, &r, columns, &Settings { region: 1e-3, ..Settings::default() });
    assert!((0.9..0.995).contains(&levels.background) && (0.34..0.36).contains(&levels.reference) && (0.34..0.36).contains(&levels.dark), "{levels:?}");
    assert!((0.04..0.3).contains(&levels.retardation.value) && (0.6..0.9).contains(&levels.gray) && levels.strong > 0.7, "{levels:?}");
    let right = kind.iter().zip(&out.mask).filter(|(a, b)| a == b).count();
    assert!(right as f64 > 0.98 * t.len() as f64, "{right} of {}", t.len());

    // Every image follows from the levels by the formulas of PLImig, here in their original order.
    let mut filtered = vec![0.0; t.len()];
    median(&t, None, columns, 5, &mut filtered);
    let low = r.iter().fold(1.0f32, |m, &v| m.min(v));
    let glass = levels.background as f32;
    let average = |f: &dyn Fn(f64) -> f64| out.retardation.iter().map(|&v| f(v.into())).sum::<f64>() / t.len() as f64;
    let usual = average(&|v| v) + 2.0 * (average(&|v| v * v) - average(&|v| v).powi(2)).sqrt();
    let mut again = vec![0.0; t.len()];
    median(&t, Some(&out.mask), columns, 5, &mut again);
    assert!(again == out.transmittance);
    for i in 0..t.len() {
        let slide = filtered[i] > glass;
        assert_eq!(out.retardation[i], if slide { low } else { r[i] });
        let (light, delay) = (f64::from(filtered[i]), f64::from(out.retardation[i]));
        let gray = !slide && light as f32 >= levels.transmittance.value as f32 && delay as f32 <= levels.retardation.value as f32;
        let white = !slide && (light as f32) < levels.transmittance.value as f32 || delay as f32 > levels.retardation.value as f32;
        assert_eq!(out.mask[i], if gray { GRAY } else if white { WHITE } else { 0 });
        assert_eq!(out.fibreless[i] > 0, gray && (delay as f32) < usual as f32);
        let p = match f64::from(out.probability[i]) { p if p > 0.95 => 1.0, p if p < 0.05 => 0.0, p => p };
        let light = f64::from(out.transmittance[i]).max(levels.dark);
        let part = p * (delay.asin() / levels.strong.asin() * (levels.gray / levels.dark).ln() / (levels.gray / light).ln().max(1e-15))
            + (1.0 - p) * delay.asin() / (levels.weak.asin() * (1.0 - p) + levels.strong.asin() * p);
        let angle = if out.mask[i] == 0 { 90.0 } else { part.clamp(0.0, 1.0).sqrt().acos().to_degrees() };
        assert!((f64::from(out.inclination[i]) - angle).abs() < 2e-3, "{i}: {} {angle}", out.inclination[i]);
        let limit = if out.inclination[i] <= 0.0 { 1 } else if out.inclination[i] >= 90.0 { 2 } else { 0 };
        assert_eq!(out.saturation[i], if limit > 0 && delay as f32 <= levels.strong as f32 { limit + 2 } else { limit });
    }
}

#[test]
fn given_levels_are_kept() {
    let (t, r, _) = section(200, 230);
    let set = Settings { background: Some(0.97), reference: Some(0.4), transmittance: Some(0.5), retardation: Some(0.1), ..Settings::default() };
    let (levels, out) = run(&t, &r, 230, &set);
    assert_eq!((levels.background, levels.reference, levels.transmittance.value, levels.retardation.value), (0.97, 0.4, 0.5, 0.1));
    assert!(out.inclination.iter().all(|a| (0.0..=90.0).contains(a)));
    // Images without any structure must not stop the program.
    for (light, delay) in [(1.0, 0.0), (0.0, 0.0), (0.5, 0.5), (f32::NAN, f32::NAN)] {
        let (_, out) = run(&vec![light; 600], &vec![delay; 600], 30, &Settings::default());
        assert!(out.inclination.iter().all(|a| (0.0..=90.0).contains(a)), "{light} {delay}");
    }
    run(&[0.5], &[0.1], 1, &Settings::default());
}

#[test]
fn regions_have_the_bits_of_the_whole() {
    let (rows, columns) = (300, 280);
    let (t, r, kind) = section(rows, columns);
    let known: Vec<u8> = kind.iter().enumerate().map(|(i, &k)| if i % columns < 140 && k > 0 { 1 } else { k }).collect();
    let mut random = Random(9);
    for (mask, radius) in [(None, 5), (Some(&known[..]), 5), (None, 2), (Some(&known[..]), 7)] {
        let (levels, whole) = run(&t, &r, columns, &Settings { radius, mask, ..Settings::default() });
        for round in 0..30 {
            // Some regions touch the border of the section, and some are a single pixel.
            let mut span = |n: usize| { let a = (random.unit() * n as f64) as usize; let b = a + 1 + (random.unit() * 100.0) as usize; if round % 5 == 0 { (a, a + 1) } else if round % 5 == 1 { (0, b) } else { (a, b.min(n)) } };
            let ((top, bottom), (left, right)) = (span(rows), span(columns));
            let (bottom, right) = (bottom.min(rows), right.min(columns));
            let (up, down, before, after) = (top.saturating_sub(2 * radius), (bottom + 2 * radius).min(rows), left.saturating_sub(2 * radius), (right + 2 * radius).min(columns));
            let part = |image: &[f32]| (up..down).flat_map(|y| image[y * columns..][before..after].to_vec()).collect::<Vec<_>>();
            let mask: Option<Vec<u8>> = mask.map(|m| (up..down).flat_map(|y| m[y * columns..][before..after].to_vec()).collect());
            let wide = after - before;
            let (_, found) = fill((down - up) * wide, |maps| region(&part(&t), &part(&r), wide, radius, mask.as_deref(), &levels, maps));
            let wanted = at(&whole, (top..bottom).flat_map(|y| (left..right).map(move |x| y * columns + x)));
            assert!(at(&found, (top - up..bottom - up).flat_map(|y| (left - before..right - before).map(move |x| y * wide + x))) == wanted, "rows {top}..{bottom}, columns {left}..{right}, radius {radius}");
        }
    }
}

/// Compares the levels, all images and the plain median.
fn compare_strips(t: &[f32], r: &[f32], columns: usize, height: usize, set: &Settings, what: &str) {
    let (levels, whole) = run(t, r, columns, set);
    let rows = t.len() / columns;
    let (mut loaded, mut passes, mut saved, mut plain) = (0, 0, Vec::new(), Vec::new());
    let mut load = |part: std::ops::Range<usize>, a: &mut [f32], b: &mut [f32], m: &mut [u8]| {
        // In rising order, without gaps, and up to multiples of the height.
        assert!(part.start == loaded && (part.end == rows || height <= 2 * set.radius || part.end % height == 0), "{what}: {part:?}");
        loaded = part.end % rows;
        passes += usize::from(loaded == 0);
        let part = part.start * columns..part.end * columns;
        a.copy_from_slice(&t[part.clone()]);
        b.copy_from_slice(&r[part.clone()]);
        if let Some(mask) = set.mask { m.copy_from_slice(&mask[part]) } else { assert!(m.is_empty()) }
    };
    let mut save = |part: std::ops::Range<usize>, maps: &Maps, median: &[f32]| {
        assert!(part.start * columns == saved.len() && median.len() == part.len() * columns);
        for i in 0..median.len() {
            saved.push([maps.transmittance[i].to_bits(), maps.retardation[i].to_bits(), maps.probability[i].to_bits(), maps.inclination[i].to_bits(), maps.mask[i].into(), maps.saturation[i].into(), maps.fibreless[i].into()]);
        }
        plain.extend_from_slice(median);
    };
    let found = strips(rows, columns, height, &Settings { mask: None, ..*set }, set.mask.is_some(), &mut load, Some(&mut save));
    assert_eq!(format!("{levels:?}"), format!("{found:?}"), "{what}");
    assert!(saved == at(&whole, 0..t.len()), "{what}");
    let mut filtered = vec![0.0; t.len()];
    median(t, None, columns, set.radius, &mut filtered);
    assert!(filtered.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}");
    assert!((4..=9).contains(&passes), "{what}: {passes} passes");
}

#[test]
fn strips_have_the_bits_of_the_whole() {
    let columns = 110;
    let (t, r, kind) = section(120, columns);
    let known: Vec<u8> = kind.iter().enumerate().map(|(i, &k)| if i % columns < 55 && k > 0 { 1 } else { k }).collect();
    let all = Settings { draws: 20, ..Settings::default() };
    for (height, set) in [
        (64, all), (1, all), (120, all), (119, all), (115, all), (5000, all), (usize::MAX, all), (64, Settings { mask: Some(&known), ..all }), (37, Settings { mask: Some(&known), radius: 2, ..all }),
        (50, Settings { region: 0.05, ..all }), (50, Settings { region: 0.0, ..all }), (50, Settings { region: 0.7, ..all }), (128, Settings { background: Some(0.97), ..all }),
        (128, Settings { background: Some(0.97), reference: Some(0.4), transmittance: Some(0.5), retardation: Some(0.1), ..all }), (90, Settings { mask: Some(&vec![0; t.len()]), ..all }),
    ] {
        compare_strips(&t, &r, columns, height, &set, &format!("height {height}, radius {}, region {}, mask {}", set.radius, set.region, set.mask.is_some()));
    }
    // Images without structure or numbers, a single column and a single pixel.
    let mut random = Random(13);
    let noise: Vec<f32> = (0..7_000).map(|_| random.unit() as f32).collect();
    for (light, delay) in [(1.0, 0.0), (0.0, 0.0), (0.5, 0.5), (f32::NAN, f32::NAN), (-1.0, -1.0)] { compare_strips(&[light; 900], &[delay; 900], 30, 12, &all, &format!("{light} {delay}")) }
    for (rows, columns) in [(500, 1), (200, 7), (7, 1000)] { let noise = &noise[..rows * columns]; compare_strips(noise, &noise.iter().map(|v| 1.0 - v).collect::<Vec<_>>(), columns, 40, &Settings { region: 0.01, ..all }, &format!("noise in {columns} columns")) }
    compare_strips(&[0.5], &[0.1], 1, 40, &all, "one pixel");
}

#[test]
fn masks_from_elsewhere_decide() {
    let columns = 280;
    let (t, r, kind) = section(300, columns);
    let mut random = Random(11);
    let tissue: Vec<u8> = kind.iter().map(|&k| u8::from(k > 0)).collect();
    let inside = |out: &Result| at(out, (0..kind.len()).filter(|&i| kind[i] > 0));
    let (levels, out) = run(&t, &r, columns, &Settings { mask: Some(&tissue), region: 1e-3, ..Settings::default() });
    assert!(out.mask.iter().zip(&kind).filter(|(a, b)| a == b).count() > kind.len() * 98 / 100, "{levels:?}");
    // Labels or anything else outside the mask, even no numbers, change neither the levels nor a pixel of the tissue.
    for round in 0..3 {
        let mut junk = |image: &[f32], most: f64| image.iter().zip(&kind).map(|(&v, &k)| if k > 0 { v } else if round == 0 { f32::NAN } else { (random.unit() * most) as f32 }).collect::<Vec<_>>();
        let (other, found) = run(&junk(&t, 3.0), &junk(&r, 1.0), columns, &Settings { mask: Some(&tissue), region: 1e-3, ..Settings::default() });
        assert_eq!(format!("{levels:?}"), format!("{other:?}"));
        assert!(inside(&found) == inside(&out));
        assert!(found.mask.iter().zip(&kind).all(|(&m, &k)| k > 0 || m == 0) && found.inclination.iter().zip(&kind).all(|(&a, &k)| k > 0 || a == 90.0));
    }
    // Known kinds of tissue are kept, also wrong ones, and the map of the myelin follows them.
    let swapped: Vec<u8> = kind.iter().map(|&k| match k { GRAY => WHITE, WHITE => GRAY, _ => 0 }).collect();
    let (_, found) = run(&t, &r, columns, &Settings { mask: Some(&swapped), ..Settings::default() });
    assert!(found.mask == swapped && found.probability.iter().zip(&swapped).all(|(&p, &k)| k == 0 || p == f32::from(k == WHITE)));
    let (_, found) = run(&t, &r, columns, &Settings { mask: Some(&vec![0; t.len()]), ..Settings::default() });
    assert!(found.mask.iter().all(|&m| m == 0) && found.inclination.iter().all(|&a| a == 90.0));
}

#[test]
fn rotation_images_give_the_modalities() {
    let (angles, offset, n) = (9, 0.2, 5000);
    let mut random = Random(3);
    let truth: Vec<[f64; 3]> = (0..n).map(|_| [random.unit() * 1000.0 + 1.0, random.unit() * PI, random.unit()]).collect();
    let images: Vec<f32> = (0..angles).flat_map(|a| truth.iter().map(move |[t, d, r]| (t / 2.0 * (1.0 + r * (2.0 * (offset + PI * a as f64 / angles as f64 - d)).sin())) as f32)).collect();
    let (mut t, mut d, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    modalities(&images, angles, offset, &mut t, &mut d, &mut r);
    for (i, v) in truth.iter().enumerate() {
        let turn = (f64::from(d[i]) - v[1]).rem_euclid(PI);
        assert!((f64::from(t[i]) / v[0] - 1.0).abs() < 1e-6 && (f64::from(r[i]) - v[2]).abs() < 1e-6 && turn.min(PI - turn) * v[2] < 1e-6, "{v:?}: {} {} {}", t[i], d[i], r[i]);
        assert!((0.0..PI).contains(&f64::from(d[i])));
    }
    modalities(&[0.0; 27], 9, 0.0, &mut t[..3], &mut d[..3], &mut r[..3]);
    assert_eq!((t[0], d[0], r[0]), (0.0, 0.0, 0.0));
}

#[test]
fn orientations_become_colours_vectors_and_counts() {
    let mut random = Random(5);
    let n = 20_000;
    let direction: Vec<f32> = (0..n).map(|_| (random.unit() * PI) as f32).collect();
    let inclination: Vec<f32> = (0..n).map(|_| ((random.unit() - 0.5) * PI) as f32).collect();
    let mask: Vec<u8> = (0..n).map(|i| u8::from(i % 5 > 0)).collect();
    let (mut hue, mut axes) = (vec![1; 3 * n], vec![1; 3 * n]);
    colours(&direction, &inclination, Some(&mask), Colours::HueBlack, &mut hue);
    colours(&direction, &inclination, None, Colours::Axes, &mut axes);
    let mut v = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let [x, y, z] = &mut v;
    unit_vectors(&direction, &inclination, [x, y, z]);
    let counts = histogram(&direction, &inclination, Some(&mask), 24, 9);
    let mut own = vec![0u64; 24 * 9];
    for i in 0..n {
        let (d, a) = (f64::from(direction[i]), f64::from(inclination[i]));
        let w = [a.cos() * d.cos(), a.cos() * d.sin(), a.sin()];
        for k in 0..3 {
            assert!((f64::from(v[k][i]) - w[k]).abs() < 1e-6);
            assert!((f64::from(axes[3 * i + k]) - (w[k].abs() * 255.0).floor()).abs() <= if (w[k].abs() * 255.0 + 5e-5).fract() < 1e-4 { 1.0 } else { 0.0 });
        }
        // The hue in six sectors, as in fastPLI.
        let (sixth, light) = (2.0 * d / PI * 3.0, 1.0 - 2.0 * a.abs() / PI);
        let (fall, rise) = (light * (1.0 - sixth.fract()), light * sixth.fract());
        let rgb = [[light, rise, 0.0], [fall, light, 0.0], [0.0, light, rise], [0.0, fall, light], [rise, 0.0, light], [light, 0.0, fall]][sixth as usize];
        for k in 0..3 { assert!((f64::from(hue[3 * i + k]) - if mask[i] > 0 { (rgb[k] * 255.0).floor() } else { 0.0 }).abs() <= 1.0) }
        if mask[i] > 0 {
            let up = if w[2] < 0.0 { -1.0 } else { 1.0 };
            let around = (up * w[1]).atan2(up * w[0]).rem_euclid(2.0 * PI);
            own[(around / (2.0 * PI) * 24.0) as usize % 24 * 9 + ((w[2].abs().acos() / (PI / 2.0) * 9.0) as usize).min(8)] += 1;
        }
    }
    let moved: u64 = counts.iter().zip(&own).map(|(a, b)| a.abs_diff(*b)).sum();
    assert!(moved <= 4 && counts.iter().sum::<u64>() == mask.iter().map(|&m| u64::from(m)).sum(), "{moved}");
}

#[test]
fn images_move_with_the_matrix() {
    let (rows, columns) = (40, 70);
    let back = [[0.9, 0.2, 3.0], [-0.15, 1.1, 1.0]];
    let place = |i: usize| { let (y, x) = ((i / columns) as f64, (i % columns) as f64); back.map(|m| m[0] * y + m[1] * x + m[2]) };
    let plane = |y: f64, x: f64| 0.3 * y - 0.7 * x + 5.0;
    let bowl = |y: f64, x: f64| 0.01 * y * y - 0.02 * x * x + 0.03 * x * y + plane(y, x);
    let paint = |f: &dyn Fn(f64, f64) -> f64| (0..rows * columns).map(|i| f((i / columns) as f64, (i % columns) as f64) as f32).collect::<Vec<_>>();
    let both = [paint(&plane), paint(&bowl)].concat();
    let mut out = vec![0.0; both.len()];
    for between in [Between::Nearest, Between::Linear, Between::Cubic] {
        transform(&both, rows, columns, back, between, &mut out);
        let mut seen = 0;
        for i in 0..rows * columns {
            let [y, x] = place(i);
            let inside = y >= 0.0 && y <= 39.0 && x >= 0.0 && x <= 69.0;
            let near = |v: f64, n: usize| v.round_ties_even().clamp(0.0, (n - 1) as f64);
            if between == Between::Nearest { assert_eq!(out[i], plane(near(y, rows), near(x, columns)) as f32); continue }
            assert_eq!(out[i].is_nan(), !inside);
            if !inside { continue }
            seen += 1;
            assert!((f64::from(out[i]) - plane(y, x)).abs() < 1e-5);
            // Cubic convolution is exact for polynomials of second degree, also at the border.
            if between == Between::Cubic { assert!((f64::from(out[rows * columns + i]) - bowl(y, x)).abs() < 1e-4, "{y} {x}") }
        }
        assert!(between == Between::Nearest || seen > 1000);
    }
    // One row or column, and images that stay where they are.
    for (rows, columns) in [(1, 9), (9, 1), (2, 2), (3, 3), (4, 4)] {
        let image: Vec<f32> = (0..rows * columns).map(|i| (i * i) as f32).collect();
        for between in [Between::Nearest, Between::Linear, Between::Cubic] {
            let mut out = vec![0.0; image.len()];
            transform(&image, rows, columns, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], between, &mut out);
            assert_eq!(out, image);
        }
    }
}
