//! Who owns which sites, and where every neighbour lives.
//!
//! Each worker owns a fixed box of space for all times. Within a worker, data
//! is ordered by time slice, then by site of one colour of the checkerboard.
use super::kernel::LANES;
use std::alloc::{alloc, dealloc, Layout};
use std::convert::TryFrom;

/// Reals per site of a spinor field: 24 components x 8 inputs.
pub const SITE: usize = 24 * LANES;
/// Reals per site of the four links leaving it, and of one clover term.
pub const LINKS: usize = 4 * 18;
pub const CLOVER: usize = 72;
/// A huge page. Fields smaller than one are cut at small pages, or a tiny lattice would take gigabytes.
const PAGE: usize = 2 << 20;
const SMALL_PAGE: usize = 4096;

pub struct Grid {
    pub t: usize,
    /// Sites of one colour in one slice of one worker.
    pub h: usize,
    pub workers: usize,
    /// Reals between the starts of two workers' parts of a spinor field.
    pub part: usize,
    /// As `part`, for a field of links.
    link_part: usize,
    /// `near[q][worker * h + i]`: neighbours of the sites with (x + y + z) % 2 == q.
    near: [Vec<Near>; 2],
    /// Workers that share a face with this one.
    pub peers: Vec<Vec<usize>>,
    /// `coords[q][worker * h + i]`: x, y, z.
    coords: [Vec<[u32; 3]>; 2],
}

/// Offsets in reals, from the first worker's slice, of one site's neighbours in space.
#[derive(Clone, Copy, Default)]
pub struct Near {
    /// Spinors at x+, x-, y+, y-, z+, z-.
    pub spinor: [u32; 6],
    /// Links at x-, y-, z- that lead here.
    pub link: [u32; 3],
}

/// Split `n` workers over x, y, z with the smallest faces. Boxes need an even z extent.
pub fn split(dims: [usize; 4], n: usize) -> Option<[usize; 3]> {
    let mut best = None;
    for px in 1..=n {
        for py in 1..=n / px {
            let pz = n / (px * py);
            let p = [px, py, pz];
            if px * py * pz != n || (0..3).any(|k| dims[k + 1] % p[k] != 0) || (dims[3] / pz) % 2 != 0 {
                continue;
            }
            let s: [usize; 3] = std::array::from_fn(|k| dims[k + 1] / p[k]);
            // Undivided directions need no exchange between workers.
            let face = |a: usize, b: usize, k: usize| if p[k] > 1 { a * b } else { 0 };
            let cost = face(s[1], s[2], 0) + face(s[0], s[2], 1) + face(s[0], s[1], 2);
            if best.is_none_or(|(c, _)| cost < c) {
                best = Some((cost, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Place neighbouring boxes on neighbouring workers, so cores that share a cache
/// or a memory region also share faces: take one factor of each direction in turn.
fn place(p: [usize; 3]) -> Vec<[usize; 3]> {
    let mut left = p;
    let mut digits = Vec::new();
    while left.iter().any(|&n| n > 1) {
        for k in 0..3 {
            if left[k] > 1 {
                let f = (2..=left[k]).find(|f| left[k] % f == 0).unwrap();
                digits.push((k, f, p[k] / left[k]));
                left[k] /= f;
            }
        }
    }
    let count = p[0] * p[1] * p[2];
    (0..count)
        .map(|mut i| {
            let mut at = [0; 3];
            for &(k, f, scale) in &digits {
                at[k] += i % f * scale;
                i /= f;
            }
            at
        })
        .collect()
}

impl Grid {
    pub fn new(dims: [usize; 4], workers: usize) -> Option<Self> {
        let p = split(dims, workers)?;
        let s: [usize; 3] = std::array::from_fn(|k| dims[k + 1] / p[k]);
        let h = s[0] * s[1] * s[2] / 2;
        let t = dims[0];
        let pages = |site: usize| {
            let bytes = t * h * site * size_of::<f32>();
            bytes.next_multiple_of(if bytes < PAGE { SMALL_PAGE } else { PAGE }) / size_of::<f32>()
        };
        let (part, link_part) = (pages(SITE), pages(LINKS));
        u32::try_from(workers * part).ok()?;
        let boxes = place(p);
        let mut owner = vec![0; workers];
        for (w, b) in boxes.iter().enumerate() {
            owner[(b[0] * p[1] + b[1]) * p[2] + b[2]] = w;
        }
        let locate = |c: [usize; 3]| {
            let b: [usize; 3] = std::array::from_fn(|k| c[k] / s[k]);
            let l: [usize; 3] = std::array::from_fn(|k| c[k] % s[k]);
            (owner[(b[0] * p[1] + b[1]) * p[2] + b[2]], ((l[0] * s[1] + l[1]) * s[2] + l[2]) / 2)
        };
        let mut near = [vec![Near::default(); workers * h], vec![Near::default(); workers * h]];
        let mut coords = [vec![[0; 3]; workers * h], vec![[0; 3]; workers * h]];
        let mut peers = vec![Vec::new(); workers];
        for x in 0..dims[1] {
            for y in 0..dims[2] {
                for z in 0..dims[3] {
                    let c = [x, y, z];
                    let (w, i) = locate(c);
                    let q = (x + y + z) % 2;
                    coords[q][w * h + i] = c.map(|v| v as u32); // `part` holds more reals than this and fits
                    for k in 0..3 {
                        for back in 0..2 {
                            let n = dims[k + 1];
                            let mut d = c;
                            d[k] = (c[k] + [1, n - 1][back]) % n;
                            let (v, j) = locate(d);
                            let site = &mut near[q][w * h + i];
                            site.spinor[2 * k + back] = (v * part + j * SITE) as u32;
                            if back == 1 {
                                site.link[k] = (v * link_part + j * LINKS + 18 * (k + 1)) as u32;
                            }
                            if v != w && !peers[w].contains(&v) {
                                peers[w].push(v);
                            }
                        }
                    }
                }
            }
        }
        Some(Self { t, h, workers, part, link_part, near, peers, coords })
    }

    pub fn near(&self, w: usize, q: usize) -> &[Near] {
        &self.near[q][w * self.h..(w + 1) * self.h]
    }

    /// Lexicographic lattice index of every site of colour `parity` in slice `t` of worker `w`.
    pub fn sites(&self, dims: [usize; 4], w: usize, parity: usize, t: usize) -> impl Iterator<Item = usize> + '_ {
        let q = (t + parity) % 2;
        self.coords[q][w * self.h..(w + 1) * self.h].iter().map(move |c| {
            let [x, y, z] = c.map(|v| v as usize);
            ((t * dims[1] + x) * dims[2] + y) * dims[3] + z
        })
    }
}

/// Raw storage for one field. Pages are placed by whoever writes them first.
pub struct Field<T> {
    ptr: *mut T,
    layout: Layout,
    part: usize,
    slice: usize,
}

// SAFETY: plain numbers behind a pointer; the solver's step order keeps accesses disjoint.
unsafe impl<T: Send> Send for Field<T> {}
// SAFETY: as above, shared access only hands out raw pointers.
unsafe impl<T: Sync> Sync for Field<T> {}

impl<T: Copy> Field<T> {
    /// `site` reals per site, `slots` slices per worker. `shade` shifts the start by a few
    /// cache lines so that fields used together do not compete for the same cache sets.
    /// `None` if the memory is missing. The contents are not initialized.
    pub fn new(g: &Grid, site: usize, slots: usize, shade: usize) -> Option<Self> {
        let slice = g.h * site;
        let part = if site == SITE { g.part } else { g.link_part };
        let shift = shade * 1088;
        assert!(matches!(site, SITE | LINKS) && slots * slice <= part && shift < PAGE);
        let bytes = g.workers.checked_mul(part)?.checked_mul(size_of::<T>())?.checked_add(PAGE)?;
        let layout = Layout::from_size_align(bytes, PAGE).ok()?;
        // SAFETY: the size is not zero.
        let raw = unsafe { alloc(layout) };
        if raw.is_null() {
            return None;
        }
        extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        // Huge pages are a hint; the result does not matter.
        // SAFETY: the range was just allocated and is page aligned.
        unsafe { madvise(raw, bytes, 14) };
        // SAFETY: `shift` is below the extra page reserved above.
        Some(Self { ptr: unsafe { raw.add(shift) }.cast(), layout, part, slice })
    }

    /// First site of `slot` for `worker`.
    #[inline(always)]
    pub fn at(&self, worker: usize, slot: usize) -> *mut T {
        // SAFETY: callers pass worker < workers and slot < slots, which `new` sized for.
        unsafe { self.ptr.add(worker * self.part + slot * self.slice) }
    }
}

impl<T> Drop for Field<T> {
    fn drop(&mut self) {
        let raw = (self.ptr as usize & !(PAGE - 1)) as *mut u8;
        // SAFETY: `ptr` lies within the first page of the allocation made with `layout`.
        unsafe { dealloc(raw, self.layout) };
    }
}
