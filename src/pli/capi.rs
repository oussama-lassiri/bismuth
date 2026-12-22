//! C interface of the 3D-PLI tools, used by `python/bismuth_pli.py`. Every function returns 0, or 1 for arguments it rejects.
use super::{odf, threshold::{self, Counts, Threshold}, tilt::{self, Fibre, Setup}};
use core::slice::{from_raw_parts, from_raw_parts_mut};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};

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
