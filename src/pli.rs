//! Image analysis for 3D polarized light imaging (3D-PLI): nerve fibre orientations from tilted measurements, fibre
//! orientation distributions, and the bootstrapped thresholds that separate strongly from weakly myelinated tissue.
//!
//! The methods are those published by the Fibre Architecture group at Forschungszentrum Jülich; every module names its
//! source. What is new is how they are computed. Results are bit-identical for every thread count.
pub mod filter;
pub mod maps;
mod math;
pub mod odf;
pub mod section;
pub mod threshold;
pub mod tilt;
#[cfg(feature = "pli-capi")]
mod capi;

/// Lanes computed side by side.
const L: usize = 8;
type Lane = [f64; L];
#[inline(always)]
fn lane(f: impl FnMut(usize) -> f64) -> Lane { core::array::from_fn(f) }
/// The first numbers of `v`, with zeros if there are fewer than a lane holds.
#[inline(always)]
fn load(v: &[f32]) -> Lane {
    let mut all = [0.0f32; L];
    match v.first_chunk() { Some(v) => all = *v, None => all[..v.len()].copy_from_slice(v) }
    lane(|l| all[l].into())
}
