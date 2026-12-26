//! C interface of the 3D-PLI tools, used by `python/bismuth_pli.py`. Every function returns 0, or 1 for arguments it rejects.
//! Pointers must be aligned for their type and must not be null, unless the function says so. Results must not overlap with
//! other arguments.
use super::{align, filter, maps::{self, Between, Colours}, odf, section::{self, Levels, Maps, Settings}, shared, slant, threshold::{self, Counts, Threshold}, tilt::{self, Fibre, Setup}};
use core::slice::{from_raw_parts, from_raw_parts_mut};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The number of this interface, which `python/bismuth_pli.py` checks. Raise both when a signature or a layout changes.
#[no_mangle]
pub extern "C" fn bismuth_pli_interface() -> c_int { 1 }

fn guard(f: impl FnOnce()) -> c_int { c_int::from(catch_unwind(AssertUnwindSafe(f)).is_err()) }

/// `images`: `tilts * angles * pixels` numbers; `tilt`: angle and direction of every tilt; `out`: 9 numbers per pixel.
/// With a `radius`, agreeing neighbours
/// are fitted together; the images must then show a single section with rows of `columns` pixels.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_fit(tilts: usize, tilt: *const f64, angles: usize, offset: f64, gain: f64, pixels: usize, images: *const f32, columns: usize, radius: usize, limit: f64, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes; `Fibre` is nine f32 in C layout.
        let (tilt, images, out) = unsafe { (from_raw_parts(tilt, 2 * tilts), from_raw_parts(images, tilts * angles * pixels), from_raw_parts_mut(out.cast::<Fibre>(), pixels)) };
        let setup = Setup { tilts: tilt.chunks(2).map(|t| (t[0], t[1])).collect(), angles, offset, gain };
        out.copy_from_slice(&if radius == 0 { tilt::fit(&setup, images) } else { tilt::fit_together(&setup, images, columns, radius, limit) });
    })
}

/// Arguments as for [`bismuth_pli_fit`]; the images must show a single section, and `radius` must be 1 to 50.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_fit_shared(tilts: usize, tilt: *const f64, angles: usize, offset: f64, gain: f64, pixels: usize, images: *const f32, columns: usize, radius: usize, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes; `Fibre` is nine f32 in C layout.
        let (tilt, images, out) = unsafe { (from_raw_parts(tilt, 2 * tilts), from_raw_parts(images, tilts * angles * pixels), from_raw_parts_mut(out.cast::<Fibre>(), pixels)) };
        let setup = Setup { tilts: tilt.chunks(2).map(|t| (t[0], t[1])).collect(), angles, offset, gain };
        out.copy_from_slice(&shared::fit_shared(&setup, images, columns, radius));
    })
}

/// Arguments as for [`bismuth_pli_fit`]; `down`: whether rows follow each other towards 270 degrees; `out`: like `images`.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_upright(tilts: usize, tilt: *const f64, angles: usize, offset: f64, gain: f64, pixels: usize, images: *const f32, columns: usize, down: c_int, radius: usize, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        let (tilt, images, out) = unsafe { (from_raw_parts(tilt, 2 * tilts), from_raw_parts(images, tilts * angles * pixels), from_raw_parts_mut(out, tilts * angles * pixels)) };
        let setup = Setup { tilts: tilt.chunks(2).map(|t| (t[0], t[1])).collect(), angles, offset, gain };
        slant::upright_into(&setup, images, columns, down != 0, radius, out);
    })
}

/// `views`: five images of `rows` by `columns`; `maps`: five maps of six numbers to begin with, replaced by the result;
/// `error`: one number, the error to expect in pixels.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_align(rows: usize, columns: usize, views: *const f32, down: c_int, maps: *mut f64, error: *mut f64) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        let (views, maps, error) = unsafe { (from_raw_parts(views, 5 * rows * columns), &mut *maps.cast::<[align::Map; 5]>(), &mut *error) };
        (*maps, *error) = align::align(views, columns, *maps, down != 0);
    })
}

/// `shape`, `block`: sections, rows, columns; `out`: the coefficients of all blocks.
/// # Safety
/// All pointers must be valid for the given sizes; `mask` may be null.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_odf(shape: *const usize, block: *const usize, direction: *const f32, inclination: *const f32, mask: *const u8, bands: usize, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        unsafe {
            let (shape, block) = (*shape.cast::<[usize; 3]>(), *block.cast::<[usize; 3]>());
            let n = shape.iter().product();
            let mask: Option<Vec<bool>> = (!mask.is_null()).then(|| from_raw_parts(mask, n).iter().map(|&m| m != 0).collect());
            let found = odf::distributions(shape, block, from_raw_parts(direction, n), from_raw_parts(inclination, n), mask.as_deref(), bands);
            from_raw_parts_mut(out, found.len()).copy_from_slice(&found);
        }
    })
}

/// `found`: value, mean above and mean below, for the retardation and then the transmittance. `out` receives the map.
/// # Safety
/// All pointers must be valid for `pixels` numbers, `found` for 6.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_probability(pixels: usize, transmittance: *const f32, retardation: *const f32, reference: f64, background: f64, part: f64, draws: usize, seed: u64, found: *mut f64, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        let (t, r, out) = unsafe { (from_raw_parts(transmittance, pixels), from_raw_parts(retardation, pixels), from_raw_parts_mut(out, pixels)) };
        let limits: [Threshold; 2] = [
            threshold::bootstrap(&Counts::of(r), part, draws, seed, threshold::retardation_threshold),
            threshold::bootstrap(&Counts::of(t), part, draws, !seed, |c| threshold::transmittance_threshold(c, reference, background)),
        ];
        // SAFETY: as above.
        unsafe { from_raw_parts_mut(found, 6) }.copy_from_slice(&limits.map(|t| [t.value, t.above, t.below]).concat());
        threshold::probability(t, r, &limits[1], &limits[0], out);
    })
}

/// `mask` may be null.
/// # Safety
/// All pointers must be valid for `pixels` values.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_median(pixels: usize, image: *const f32, mask: *const u8, columns: usize, radius: usize, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        let (image, mask, out) = unsafe { (from_raw_parts(image, pixels), given(mask, pixels), from_raw_parts_mut(out, pixels)) };
        filter::median(image, mask, columns, radius, out);
    })
}
/// `n` values, or nothing for a null pointer.
/// # Safety
/// `mask` must be null or valid for `n` values.
unsafe fn given<'a>(mask: *const u8, n: usize) -> Option<&'a [u8]> {
    // SAFETY: the caller vouches for the size.
    (!mask.is_null()).then(|| unsafe { from_raw_parts(mask, n) })
}

/// The 15 numbers of `Levels` in order.
const LEVELS: usize = 15;
fn list(l: &Levels) -> [f64; LEVELS] {
    let (t, r) = (l.transmittance, l.retardation);
    [l.background, l.reference, t.value, t.above, t.below, r.value, r.above, r.below, l.gray, l.dark, l.strong, l.weak, l.clear, l.least, l.usual]
}
fn levels([background, reference, a, b, c, d, e, f, gray, dark, strong, weak, clear, least, usual]: [f64; LEVELS]) -> Levels {
    let limit = |value, above, below| Threshold { value, above, below };
    Levels { background, reference, transmittance: limit(a, b, c), retardation: limit(d, e, f), gray, dark, strong, weak, clear, least, usual }
}
/// # Safety
/// All pointers must be valid for `n` values while the result is used, and no two may overlap.
unsafe fn results<'a>(n: usize, [t, r, p, i]: [*mut f32; 4], [m, s, f]: [*mut u8; 3]) -> Maps<'a> {
    // SAFETY: the caller vouches for the sizes and that nothing overlaps.
    let ([t, r, p, i], [m, s, f]) = unsafe { ([t, r, p, i].map(|p| from_raw_parts_mut(p, n)), [m, s, f].map(|p| from_raw_parts_mut(p, n))) };
    Maps { transmittance: t, retardation: r, probability: p, inclination: i, mask: m, saturation: s, fibreless: f }
}

/// `known`: a mask from elsewhere, or null. `found`: background, reference, transmittance and retardation thresholds; NaN
/// lets the program find them. On return the numbers of `Levels` in order. `images`: transmittance, retardation,
/// probability, inclination. `marks`: mask, saturation, fibreless.
/// # Safety
/// All pointers must be valid for `pixels` values, `found` for 15.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_section(pixels: usize, columns: usize, transmittance: *const f32, retardation: *const f32, known: *const u8, radius: usize, region: f64, part: f64, draws: usize, seed: u64, found: *mut f64, images: *const [*mut f32; 4], marks: *const [*mut u8; 3]) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes, and that no two results overlap.
        let (t, r, mask, found, mut maps) = unsafe { (from_raw_parts(transmittance, pixels), from_raw_parts(retardation, pixels), given(known, pixels), &mut *found.cast::<[f64; LEVELS]>(), results(pixels, *images, *marks)) };
        *found = list(&section::analyse(t, r, columns, &settings(radius, region, part, draws, seed, found, mask), &mut maps));
    })
}
fn settings<'a>(radius: usize, region: f64, part: f64, draws: usize, seed: u64, found: &[f64; LEVELS], mask: Option<&'a [u8]>) -> Settings<'a> {
    let known = |v: f64| Some(v).filter(|v| !v.is_nan());
    Settings { radius, region, draws, part, seed, background: known(found[0]), reference: known(found[1]), transmittance: known(found[2]), retardation: known(found[3]), mask }
}
/// Fills the rows from the first number to the second of transmittance, retardation and mask (null if there is none).
type Load = extern "C" fn(usize, usize, *mut f32, *mut f32, *mut u8) -> c_int;
/// Takes the results of these rows: `images` and `marks` as in `bismuth_pli_section`, then the plain median.
type Save = extern "C" fn(usize, usize, *const [*const f32; 4], *const [*const u8; 3], *const f32) -> c_int;
/// `bismuth_pli_section` for sections of any size, strip by strip. Both functions return 0, or anything else to stop.
/// # Safety
/// `found` must be valid for 15 values. `load` and `save` must stay inside the given rows of `columns` pixels.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_strips(rows: usize, columns: usize, height: usize, load: Load, masked: c_int, save: Option<Save>, radius: usize, region: f64, part: f64, draws: usize, seed: u64, found: *mut f64) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the size.
        let found = unsafe { &mut *found.cast::<[f64; LEVELS]>() };
        let set = settings(radius, region, part, draws, seed, found, None);
        let mut load = |rows: core::ops::Range<usize>, t: &mut [f32], r: &mut [f32], mask: &mut [u8]| {
            let mask = if masked != 0 { mask.as_mut_ptr() } else { core::ptr::null_mut() };
            assert!(load(rows.start, rows.end, t.as_mut_ptr(), r.as_mut_ptr(), mask) == 0, "bismuth::pli: the caller stopped while loading");
        };
        let mut save = save.map(|save| move |rows: core::ops::Range<usize>, maps: &Maps, plain: &[f32]| {
            let images = [&*maps.transmittance, maps.retardation, maps.probability, maps.inclination].map(<[f32]>::as_ptr);
            let marks = [&*maps.mask, maps.saturation, maps.fibreless].map(<[u8]>::as_ptr);
            assert!(save(rows.start, rows.end, &images, &marks, plain.as_ptr()) == 0, "bismuth::pli: the caller stopped while saving");
        });
        *found = list(&section::strips(rows, columns, height, &set, masked != 0, &mut load, save.as_mut().map(|s| s as &mut section::Save)));
    })
}
/// A part of a section, from the 15 numbers that `bismuth_pli_section` returned in `found`.
/// # Safety
/// As for `bismuth_pli_section`.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_region(pixels: usize, columns: usize, transmittance: *const f32, retardation: *const f32, known: *const u8, radius: usize, found: *const f64, images: *const [*mut f32; 4], marks: *const [*mut u8; 3]) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes, and that no two results overlap.
        let (t, r, mask, found, mut maps) = unsafe { (from_raw_parts(transmittance, pixels), from_raw_parts(retardation, pixels), given(known, pixels), *found.cast::<[f64; LEVELS]>(), results(pixels, *images, *marks)) };
        section::region(t, r, columns, radius, mask, &levels(found), &mut maps);
    })
}

/// `images`: `angles * pixels` values.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_modalities(angles: usize, offset: f64, pixels: usize, images: *const f32, transmittance: *mut f32, direction: *mut f32, retardation: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        let (images, [t, d, r]) = unsafe { (from_raw_parts(images, angles * pixels), [transmittance, direction, retardation].map(|p| from_raw_parts_mut(p, pixels))) };
        maps::modalities(images, angles, offset, t, d, r);
    })
}

/// `kind`: 0 hue and black, 1 axes, each 3 bytes per pixel in `out`; 2 unit vectors, 3 images of f32 in `out`. No other.
/// # Safety
/// All pointers must be valid for the given sizes; `mask` may be null.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_orientation(pixels: usize, direction: *const f32, inclination: *const f32, mask: *const u8, kind: c_int, out: *mut u8) -> c_int {
    guard(|| {
        assert!((0..=2).contains(&kind), "bismuth::pli: unknown kind of orientation image");
        // SAFETY: the caller vouches for the sizes, and for the alignment of `out` for f32 with `kind` 2.
        unsafe {
            let (d, i) = (from_raw_parts(direction, pixels), from_raw_parts(inclination, pixels));
            if kind == 2 { return maps::unit_vectors(d, i, core::array::from_fn(|k| from_raw_parts_mut(out.cast::<f32>().add(k * pixels), pixels))) }
            maps::colours(d, i, given(mask, pixels), if kind == 0 { Colours::HueBlack } else { Colours::Axes }, from_raw_parts_mut(out, 3 * pixels));
        }
    })
}

/// `out`: `around * steep` counts.
/// # Safety
/// All pointers must be valid for the given sizes; `mask` may be null.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_histogram(pixels: usize, direction: *const f32, inclination: *const f32, mask: *const u8, around: usize, steep: usize, out: *mut u64) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes.
        unsafe { from_raw_parts_mut(out, around * steep).copy_from_slice(&maps::histogram(from_raw_parts(direction, pixels), from_raw_parts(inclination, pixels), given(mask, pixels), around, steep)) }
    })
}

/// `back`: two rows of three numbers; `between`: 0 nearest, 1 linear, 2 cubic.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_transform(count: usize, rows: usize, columns: usize, images: *const f32, back: *const f64, between: c_int, out: *mut f32) -> c_int {
    guard(|| {
        let n = count * rows * columns;
        // SAFETY: the caller vouches for the sizes.
        let (images, back, out) = unsafe { (from_raw_parts(images, n), *back.cast::<[[f64; 3]; 2]>(), from_raw_parts_mut(out, n)) };
        maps::transform(images, rows, columns, back, [Between::Nearest, Between::Linear, Between::Cubic][between as usize], out);
    })
}
