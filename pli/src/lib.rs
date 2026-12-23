//! Image analysis for 3D polarized light imaging (3D-PLI): masks, myelin map and inclination of whole brain sections,
//! nerve fibre orientations from tilted measurements, fibre orientation distributions, colour images and image
//! transformations.
//!
//! Most methods are those published by the Fibre Architecture group at Forschungszentrum Jülich; every module names its
//! source. New are the modules `align`, `slant` and `shared` for tilted views, and how the rest is computed. Results are bit-identical for every thread count.
use std::sync::Mutex;

/// Defines a function that is compiled twice: for AVX2, used where the CPU has it, and for any CPU. No fused operations
/// are used, so both give the same bits. Generic parameters are written twice: with their bounds and by name.
macro_rules! wide {
    ($(#[$doc:meta])* $see:vis fn $name:ident [$($bound:tt)*] [$($by:ident),*] ($($a:ident: $t:ty),* $(,)?) $(-> $out:ty)? $body:block) => {
        $(#[$doc])* #[allow(clippy::too_many_arguments)]
        $see fn $name<$($bound)*>($($a: $t),*) $(-> $out)? {
            #[allow(clippy::too_many_arguments)] #[inline(always)]
            fn plain<$($bound)*>($($a: $t),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")] #[allow(clippy::too_many_arguments)] #[target_feature(enable = "avx2")]
            unsafe fn avx2<$($bound)*>($($a: $t),*) $(-> $out)? { plain::<$($by),*>($($a),*) }
            #[cfg(target_arch = "x86_64")]
            // SAFETY: called only after AVX2 was detected on this CPU.
            if std::is_x86_feature_detected!("avx2") { return unsafe { avx2::<$($by),*>($($a),*) } }
            plain::<$($by),*>($($a),*)
        }
    };
}
pub mod align;
pub mod filter;
pub mod maps;
mod math;
pub mod odf;
pub mod section;
pub mod shared;
pub mod slant;
pub mod threshold;
pub mod tilt;
mod capi;

const CHUNK: usize = 4096; // numbers per task
/// Runs `f` on every item. Threads claim items one by one, which suits cores of different speed.
fn each<I: ExactSizeIterator + Send>(items: I, f: impl Fn(I::Item) + Sync) {
    let (count, items) = (items.len(), Mutex::new(items));
    bismuth::parallel_team(count, &|| loop {
        let Some(item) = items.lock().unwrap().next() else { break }; // the lock ends here, before the work
        f(item);
    });
}

/// Touches every memory page of a result before it is computed, each thread in an area of its own. In fresh memory the
/// threads would otherwise meet in the same huge page, and each would clear all of it.
fn settle<T: Copy + Default + Send>(out: &mut [T]) {
    let step = 4096 / core::mem::size_of::<T>();
    each(out.chunks_mut(512 * step), |area| for page in area.chunks_mut(step) { page[0] = T::default() });
}

/// `f` of every index up to `count`, computed by all threads.
fn collect<T: Copy + Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = Vec::with_capacity(count);
    each(out.spare_capacity_mut()[..count].chunks_mut(CHUNK).enumerate(), |(c, out)| for (i, o) in out.iter_mut().enumerate() { o.write(f(c * CHUNK + i)); });
    // SAFETY: there is room for `count` numbers, and `each` has written all of them.
    unsafe { out.set_len(count) };
    out
}

/// Copies what the images say about `count` pixels from `first` on, and returns how far apart the images are in `out`. Images
/// of 2048 x 2048 pixels lie a power of two apart, where the numbers of a pixel push each other out of the cache.
fn excerpt<T: Copy>(images: &[T], pixels: usize, first: usize, count: usize, out: &mut Vec<T>) -> usize {
    let apart = if count < 64 { count } else { count.next_multiple_of(16) + 16 };
    out.clear();
    for image in images.chunks(pixels) {
        out.extend_from_slice(&image[first..][..count]);
        out.resize(out.len() + apart - count, image[first]);
    }
    apart
}

/// Numbers per pixel, one line of a row after the other.
struct Lines { of: Vec<f32>, lines: usize, columns: usize }
impl Lines {
    fn new(lines: usize, columns: usize, pixels: usize) -> Self { Self { of: vec![0.0; lines * pixels], lines, columns } }
    #[inline(always)]
    fn line(&self, row: usize, k: usize) -> &[f32] { &self.of[(row * self.lines + k) * self.columns..][..self.columns] }
    /// All lines of every row, to change them.
    fn rows(&mut self) -> core::slice::ChunksMut<'_, f32> { self.of.chunks_mut(self.lines * self.columns) }
    /// Computes every row with `f`.
    fn fill(mut self, f: impl Fn(usize, &mut [f32]) + Sync) -> Self {
        each(self.rows().enumerate(), |(row, out)| f(row, out));
        self
    }
}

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
