//! C interface of the 3D-PLI tools, used by `python/bismuth_pli.py`. Every function returns 0, or 1 for arguments it rejects.
//! Pointers must be aligned for their type and must not be null, unless the function says so: others are rejected, as are sizes
//! that no memory can hold. Results must not overlap with other arguments.
use super::{align, filter, maps::{self, Between, Colours}, odf, section::{self, Levels, Maps, Settings}, shared, slant, threshold::{self, Counts, Threshold}, tilt::{self, Fibre, Setup}};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The number of this interface, which `python/bismuth_pli.py` checks. Raise both when a signature or a layout changes.
#[no_mangle]
pub extern "C" fn bismuth_pli_interface() -> c_int { 1 }

fn guard(f: impl FnOnce()) -> c_int { c_int::from(catch_unwind(AssertUnwindSafe(f)).is_err()) }

/// The product of the given sizes.
fn size(sizes: &[usize]) -> usize {
    sizes.iter().try_fold(1usize, |all, &n| all.checked_mul(n)).expect("bismuth::pli: sizes that fit into memory needed")
}
/// Stops unless `n` values can lie at `p`.
fn check<T>(p: *const T, n: usize) {
    assert!(!p.is_null() && p.is_aligned(), "bismuth::pli: pointers that are not null and aligned for their type needed");
    assert!(size(&[n, core::mem::size_of::<T>()]) <= isize::MAX as usize, "bismuth::pli: sizes that fit into memory needed");
}
/// `n` values to read.
/// # Safety
/// A pointer that `check` accepts must be valid for `n` values while the result is used.
unsafe fn input<'a, T>(p: *const T, n: usize) -> &'a [T] {
    check(p, n);
    // SAFETY: not null, aligned and of a possible size; the caller vouches for the rest.
    unsafe { core::slice::from_raw_parts(p, n) }
}
/// `n` values to write.
/// # Safety
/// As for `input`, and nothing else may use the values in the meantime.
unsafe fn output<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    check(p, n);
    // SAFETY: not null, aligned and of a possible size; the caller vouches for the rest.
    unsafe { core::slice::from_raw_parts_mut(p, n) }
}
/// One value to read.
/// # Safety
/// As for `input`.
unsafe fn value<T: Copy>(p: *const T) -> T {
    // SAFETY: the caller's.
    unsafe { input(p, 1)[0] }
}

/// `images`: `tilts * angles * pixels` numbers; `tilt`: angle and direction of every tilt; `out`: 9 numbers per pixel.
/// With a `radius`, agreeing neighbours
/// are fitted together; the images must then show a single section with rows of `columns` pixels.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_fit(tilts: usize, tilt: *const f64, angles: usize, offset: f64, gain: f64, pixels: usize, images: *const f32, columns: usize, radius: usize, limit: f64, out: *mut f32) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the sizes; `Fibre` is nine f32 in C layout.
        let (tilt, images, out) = unsafe { (input(tilt, size(&[2, tilts])), input(images, size(&[tilts, angles, pixels])), output(out.cast::<Fibre>(), pixels)) };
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
        let (tilt, images, out) = unsafe { (input(tilt, size(&[2, tilts])), input(images, size(&[tilts, angles, pixels])), output(out.cast::<Fibre>(), pixels)) };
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
        let (tilt, images, out) = unsafe { (input(tilt, size(&[2, tilts])), input(images, size(&[tilts, angles, pixels])), output(out, size(&[tilts, angles, pixels]))) };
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
        let (views, maps, error) = unsafe { (input(views, size(&[5, rows, columns])), &mut output(maps.cast::<[align::Map; 5]>(), 1)[0], &mut output(error, 1)[0]) };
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
            let (shape, block) = (value(shape.cast::<[usize; 3]>()), value(block.cast::<[usize; 3]>()));
            let n = size(&shape);
            check(out, 0); // before the work
            let mask: Option<Vec<bool>> = given(mask, n).map(|mask| mask.iter().map(|&m| m != 0).collect());
            let found = odf::distributions(shape, block, input(direction, n), input(inclination, n), mask.as_deref(), bands);
            output(out, found.len()).copy_from_slice(&found);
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
        let (t, r, found, out) = unsafe { (input(transmittance, pixels), input(retardation, pixels), output(found, 6), output(out, pixels)) };
        let limits: [Threshold; 2] = [
            threshold::bootstrap(&Counts::of(r), part, draws, seed, threshold::retardation_threshold),
            threshold::bootstrap(&Counts::of(t), part, draws, !seed, |c| threshold::transmittance_threshold(c, reference, background)),
        ];
        found.copy_from_slice(&limits.map(|t| [t.value, t.above, t.below]).concat());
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
        let (image, mask, out) = unsafe { (input(image, pixels), given(mask, pixels), output(out, pixels)) };
        filter::median(image, mask, columns, radius, out);
    })
}
/// `n` values, or nothing for a null pointer.
/// # Safety
/// `mask` must be null or valid for `n` values.
unsafe fn given<'a>(mask: *const u8, n: usize) -> Option<&'a [u8]> {
    // SAFETY: the caller vouches for the size.
    (!mask.is_null()).then(|| unsafe { input(mask, n) })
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
    let ([t, r, p, i], [m, s, f]) = unsafe { ([t, r, p, i].map(|p| output(p, n)), [m, s, f].map(|p| output(p, n))) };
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
        let (t, r, mask, found, mut maps) = unsafe { (input(transmittance, pixels), input(retardation, pixels), given(known, pixels), &mut output(found.cast::<[f64; LEVELS]>(), 1)[0], results(pixels, value(images), value(marks))) };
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
/// `found` must be valid for 15 values. `load` must not be null, `save` may be. `load` and `save` must stay inside the given rows of `columns` pixels.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_strips(rows: usize, columns: usize, height: usize, load: Option<Load>, masked: c_int, save: Option<Save>, radius: usize, region: f64, part: f64, draws: usize, seed: u64, found: *mut f64) -> c_int {
    guard(|| {
        // SAFETY: the caller vouches for the size.
        let found = unsafe { &mut output(found.cast::<[f64; LEVELS]>(), 1)[0] };
        let load = load.expect("bismuth::pli: a function that loads the rows needed");
        size(&[rows, columns, core::mem::size_of::<f32>()]);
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
        let (t, r, mask, found, mut maps) = unsafe { (input(transmittance, pixels), input(retardation, pixels), given(known, pixels), value(found.cast::<[f64; LEVELS]>()), results(pixels, value(images), value(marks))) };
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
        let (images, [t, d, r]) = unsafe { (input(images, size(&[angles, pixels])), [transmittance, direction, retardation].map(|p| output(p, pixels))) };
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
        let n = size(&[3, pixels]);
        // SAFETY: the caller vouches for the sizes; `output` checks the alignment of `out` for f32 with `kind` 2.
        unsafe {
            let (d, i) = (input(direction, pixels), input(inclination, pixels));
            if kind == 2 {
                let (x, rest) = output(out.cast::<f32>(), n).split_at_mut(pixels);
                let (y, z) = rest.split_at_mut(pixels);
                return maps::unit_vectors(d, i, [x, y, z])
            }
            maps::colours(d, i, given(mask, pixels), if kind == 0 { Colours::HueBlack } else { Colours::Axes }, output(out, n));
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
        unsafe { output(out, size(&[around, steep])).copy_from_slice(&maps::histogram(input(direction, pixels), input(inclination, pixels), given(mask, pixels), around, steep)) }
    })
}

/// `back`: two rows of three numbers; `between`: 0 nearest, 1 linear, 2 cubic.
/// # Safety
/// All pointers must be valid for the given sizes.
#[no_mangle]
pub unsafe extern "C" fn bismuth_pli_transform(count: usize, rows: usize, columns: usize, images: *const f32, back: *const f64, between: c_int, out: *mut f32) -> c_int {
    guard(|| {
        let n = size(&[count, rows, columns]);
        // SAFETY: the caller vouches for the sizes.
        let (images, back, out) = unsafe { (input(images, n), value(back.cast::<[[f64; 3]; 2]>()), output(out, n)) };
        maps::transform(images, rows, columns, back, [Between::Nearest, Between::Linear, Between::Cubic][between as usize], out);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr::{null, null_mut};

    const HUGE: usize = usize::MAX / 2 + 2; // twice this is 2

    #[test]
    fn null_pointers_are_rejected() {
        let (x, mut y, mut z, mut bytes, mut numbers) = ([0.5f32; 4], [0.0f32; 12], [0.0f32; 4], [0u8; 12], [f64::NAN; LEVELS]);
        let (x, y, z, bytes, found) = (x.as_ptr(), y.as_mut_ptr(), z.as_mut_ptr(), bytes.as_mut_ptr(), numbers.as_mut_ptr());
        let (sizes, back) = ([1usize, 2, 2], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0f64]);
        // SAFETY: every array holds what is asked for, or is null.
        unsafe {
            assert_eq!(bismuth_pli_median(4, null(), null(), 2, 1, y), 1);
            assert_eq!(bismuth_pli_median(4, x, null(), 2, 1, null_mut()), 1);
            assert_eq!(bismuth_pli_median(4, x, null(), 2, 1, y), 0); // no mask is fine
            for kind in 0..3 {
                assert_eq!(bismuth_pli_orientation(4, x, null(), null(), kind, y.cast()), 1);
                assert_eq!(bismuth_pli_orientation(4, x, x, null(), kind, null_mut()), 1);
                assert_eq!(bismuth_pli_orientation(4, x, x, null(), kind, y.cast()), 0);
            }
            assert_eq!(bismuth_pli_histogram(4, x, x, null(), 2, 2, null_mut()), 1);
            assert_eq!(bismuth_pli_transform(1, 2, 2, x, null(), 0, y), 1);
            assert_eq!(bismuth_pli_transform(1, 2, 2, x, back.as_ptr(), 0, y), 0);
            assert_eq!(bismuth_pli_odf(null(), sizes.as_ptr(), x, x, null(), 2, y), 1);
            assert_eq!(bismuth_pli_odf(sizes.as_ptr(), sizes.as_ptr(), x, x, null(), 2, null_mut()), 1);
            assert_eq!(bismuth_pli_odf(sizes.as_ptr(), sizes.as_ptr(), x, x, null(), 2, y), 0);
            assert_eq!(bismuth_pli_probability(4, x, x, 1.0, 0.0, 1.0, 1, 0, null_mut(), z), 1);
            assert_eq!(bismuth_pli_modalities(3, 0.0, 1, x, z, null_mut(), z.add(1)), 1);
            assert_eq!(bismuth_pli_fit(1, null(), 3, 0.0, 1.0, 1, x, 1, 0, 0.0, y), 1);
            assert_eq!(bismuth_pli_align(128, 128, null(), 0, found, found), 1);
            assert_eq!(bismuth_pli_section(4, 2, x, x, null(), 1, 0.1, 1.0, 1, 0, found, null(), null()), 1);
            let (images, marks) = ([y, y.add(4), y.add(8), null_mut()], [bytes, bytes.add(4), bytes.add(8)]);
            assert_eq!(bismuth_pli_section(4, 2, x, x, null(), 1, 0.1, 1.0, 1, 0, found, &images, &marks), 1);
            assert_eq!(bismuth_pli_region(4, 2, x, x, null(), 1, null(), &images, &marks), 1);
            assert_eq!(bismuth_pli_strips(2, 2, 2, None, 0, None, 1, 0.1, 1.0, 1, 0, found), 1);
        }
    }

    #[test]
    fn sizes_beyond_any_memory_are_rejected() {
        extern "C" fn load(_: usize, _: usize, _: *mut f32, _: *mut f32, _: *mut u8) -> c_int { panic!("nothing to load") }
        let (x, mut y, mut counts, mut numbers) = ([0.5f32; 12], [0.0f32; 12], [0u64; 4], [f64::NAN; LEVELS]);
        let (x, y, counts, found) = (x.as_ptr(), y.as_mut_ptr(), counts.as_mut_ptr(), numbers.as_mut_ptr());
        let (tilt, back, block) = ([0.0f64; 4], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0f64], [1usize; 3]);
        // SAFETY: the sizes are refused before any array is used.
        unsafe {
            assert_eq!(bismuth_pli_fit(HUGE, tilt.as_ptr(), 1, 0.0, 1.0, 1, x, 1, 0, 0.0, y), 1);
            assert_eq!(bismuth_pli_fit(2, tilt.as_ptr(), HUGE, 0.0, 1.0, 1, x, 1, 0, 0.0, y), 1);
            assert_eq!(bismuth_pli_fit_shared(2, tilt.as_ptr(), HUGE, 0.0, 1.0, 1, x, 1, 1, y), 1);
            assert_eq!(bismuth_pli_upright(2, tilt.as_ptr(), HUGE, 0.0, 1.0, 1, x, 1, 0, 1, y), 1);
            assert_eq!(bismuth_pli_align(HUGE, 2, x, 0, found, found), 1);
            assert_eq!(bismuth_pli_odf([HUGE, 2, 1].as_ptr(), block.as_ptr(), x, x, null(), 2, y), 1);
            assert_eq!(bismuth_pli_modalities(HUGE, 0.0, 2, x, y, y.add(4), y.add(8)), 1);
            assert_eq!(bismuth_pli_orientation(usize::MAX / 3 + 1, x, x, null(), 0, y.cast()), 1);
            assert_eq!(bismuth_pli_histogram(4, x, x, null(), HUGE, 2, counts), 1);
            assert_eq!(bismuth_pli_transform(HUGE, 2, 1, x, back.as_ptr(), 0, y), 1);
            assert_eq!(bismuth_pli_median(isize::MAX as usize / 4 + 1, x, null(), 1, 1, y), 1); // more bytes than a slice may have
            assert_eq!(bismuth_pli_strips(HUGE, 2, 2, Some(load), 0, None, 1, 0.1, 1.0, 1, 0, found), 1);
        }
    }

    #[test]
    fn misaligned_pointers_are_rejected() {
        let (x, mut y) = ([0.5f32; 4], [0.0f32; 13]);
        let (x, odd) = (x.as_ptr(), y.as_mut_ptr().cast::<u8>().wrapping_add(1));
        // SAFETY: all arrays have room for the sizes, also one byte further on.
        unsafe {
            assert_eq!(bismuth_pli_orientation(4, x, x, null(), 2, odd), 1); // numbers
            for kind in 0..2 { assert_eq!(bismuth_pli_orientation(4, x, x, null(), kind, odd), 0) } // bytes
            assert_eq!(bismuth_pli_median(4, x, null(), 2, 1, odd.cast()), 1);
            assert_eq!(bismuth_pli_median(3, x.byte_add(1), null(), 1, 1, odd.wrapping_add(3).cast()), 1);
        }
    }
}
