//! Sizes of the region with the strongest retardation that are no part of the tissue are refused, by the whole and by strips.
use bismuth_pli::section::{analyse, strips, Maps, Settings};

const COLUMNS: usize = 20;

fn whole(t: &[f32], r: &[f32], set: &Settings) {
    let (mut a, mut b, mut c, mut d) = (t.to_vec(), t.to_vec(), t.to_vec(), t.to_vec());
    let (mut m, mut s, mut f) = (vec![0; t.len()], vec![0; t.len()], vec![0; t.len()]);
    analyse(t, r, COLUMNS, set, &mut Maps { transmittance: &mut a, retardation: &mut b, probability: &mut c, inclination: &mut d, mask: &mut m, saturation: &mut s, fibreless: &mut f });
}

#[test]
fn the_region_is_a_part_of_the_tissue() {
    let t: Vec<f32> = (0..400).map(|i| 0.2 + (i * 37 % 101) as f32 / 150.0).collect();
    let r: Vec<f32> = t.iter().map(|v| 0.9 - v).collect();
    for (region, fits) in [(0.0, true), (1e-4, true), (1.0, true), (1.5, false), (-0.1, false), (f64::NAN, false), (f64::INFINITY, false)] {
        let set = Settings { region, draws: 2, radius: 1, ..Settings::default() };
        assert_eq!(std::panic::catch_unwind(|| whole(&t, &r, &set)).is_ok(), fits, "{region}");
        let in_strips = std::panic::catch_unwind(|| {
            strips(20, COLUMNS, 8, &set, false, &mut |rows, a, b, _| {
                a.copy_from_slice(&t[rows.start * COLUMNS..rows.end * COLUMNS]);
                b.copy_from_slice(&r[rows.start * COLUMNS..rows.end * COLUMNS]);
            }, None)
        });
        assert_eq!(in_strips.is_ok(), fits, "{region} in strips");
    }
}
