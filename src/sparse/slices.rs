//! The same matrix rearranged for fast products with one vector. The results are bit-identical.
//!
//! Within each task of up to 4096 rows, rows of equal length are collected and stored eight at a time. Entry `j` of eight such
//! rows forms a block, stored as compactly as it allows: consecutive columns need only the first one, columns close to
//! each other 16 bits each, and eight equal values are kept once. Each row still adds its entries in the usual order.
use super::Csr;
use crate::iterative::{each, CHUNK};
use core::{any::TypeId, array::from_fn, ops::Range};

/// Columns of a block: `base..base + 8`, `base` + 16 bits, or 32 bits. `SAME` marks one value for the whole block.
const RUN: u8 = 0;
const NEAR: u8 = 1;
const FAR: u8 = 2;
const SAME: u8 = 4;

/// `slices` holds, for eight rows at a time, the number of blocks and whether some rows have entries beyond them.
#[derive(Default)]
struct Task<T> {
    order: Vec<u16>, slices: Vec<(u32, bool)>, kind: Vec<u8>, base: Vec<u32>,
    near: Vec<[u16; 8]>, far: Vec<[u32; 8]>, all: Vec<[T; 8]>, one: Vec<T>,
}
/// `step` is the number of rows in a task.
pub(super) struct Slices<T> { cols: usize, pub step: usize, tasks: Vec<Task<T>> }

impl<T: Copy + Default + PartialEq + Into<f64> + Send + Sync + 'static> Slices<T> {
    /// Arranges `a` with the values `val`, which may be rounded ones.
    pub fn new<S: Sync>(a: &Csr<S>, val: &[T]) -> Self {
        assert_eq!(val.len(), a.col.len());
        // Tasks of 4096 to 16384 entries, about 32 of them if there are few, in steps that divide the solvers' tasks.
        let rows = |entries: usize| (entries * a.rows / a.col.len().max(1)).max(1);
        let step = (a.rows / 32).clamp(rows(CHUNK), rows(4 * CHUNK)).next_power_of_two().clamp(64, CHUNK);
        let mut tasks: Vec<Task<T>> = Vec::new();
        tasks.resize_with(a.rows.div_ceil(step), Task::default);
        each(tasks.iter_mut().enumerate(), |(t, task)| {
            let start = &a.start[t * step..=((t + 1) * step).min(a.rows)];
            let len = |r: u16| start[r as usize + 1] - start[r as usize];
            task.order = (0..start.len() - 1).map(|r| r as u16).collect();
            task.order.sort_by_key(|&r| len(r)); // stable, so neighbours stay together
            for rows in task.order.as_chunks::<8>().0 {
                let blocks = len(rows[0]);
                task.slices.push((blocks as u32, len(rows[7]) > blocks));
                for j in 0..blocks {
                    let c: [u32; 8] = from_fn(|l| a.col[start[rows[l] as usize] + j]);
                    let v: [T; 8] = from_fn(|l| val[start[rows[l] as usize] + j]);
                    let base = c.iter().copied().min().unwrap();
                    let same = if v.iter().all(|x| *x == v[0]) { SAME } else { 0 };
                    if same == 0 { task.all.push(v) } else { task.one.push(v[0]) }
                    task.base.push(base);
                    task.kind.push(same | if (0..8).all(|l| c[l] - base == l as u32) { RUN }
                        else if c.iter().all(|c| c - base < 1 << 16) { task.near.push(c.map(|c| (c - base) as u16)); NEAR }
                        else { task.far.push(c); FAR });
                }
            }
        });
        Self { cols: a.cols, step, tasks }
    }

    /// The given rows of the product, or false if they do not start and end at tasks. `a` and `val` are those of `new`.
    pub fn mul<S>(&self, a: &Csr<S>, val: &[T], cast: impl Fn(f64) -> T + Copy, rows: Range<usize>, x: &[T], y: &mut [T]) -> bool {
        if self.cols > 1 << 31 { return false } // the AVX2 gather reads its positions as signed 32-bit numbers
        let step = self.step;
        if rows.start % step != 0 || (rows.end % step != 0 && rows.end != a.rows) { return false }
        assert!(rows.start <= rows.end && rows.end <= a.rows, "bismuth::sparse: rows out of range");
        assert!(x.len() >= self.cols && y.len() == rows.len(), "bismuth::sparse: x or y has the wrong length");
        for ((t, task), y) in self.tasks.iter().enumerate().skip(rows.start / step).zip(y.chunks_mut(step)) {
            let start = &a.start[t * step..];
            #[cfg(target_arch = "x86_64")]
            if crate::avx2_fma() {
                // SAFETY: AVX2 was detected. All columns in `task` are below `self.cols`, and `x` is at least that long.
                unsafe { rows_avx2(task, start, &a.col, val, cast, x, y) }
                continue
            }
            multiply(task, start, &a.col, val, cast, x, y, |base, c| from_fn(|l| x[base + c[l] as usize].into()));
        }
        true
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows_avx2<T: Copy + Into<f64> + 'static>(
    task: &Task<T>, start: &[usize], col: &[u32], val: &[T], cast: impl Fn(f64) -> T, x: &[T], y: &mut [T],
) {
    // SAFETY: the caller guarantees AVX2 and columns inside `x`.
    multiply(task, start, col, val, cast, x, y, |base, c| unsafe { fetch(x.as_ptr().add(base), c) });
}

/// Reads eight numbers at once, as f64.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fetch<T: Copy + Into<f64> + 'static>(x: *const T, c: &[u32; 8]) -> [f64; 8] {
    use core::arch::x86_64::*;
    let mut out = [0.0; 8];
    // SAFETY: the caller guarantees that all eight positions lie inside `x`; the types were compared before each cast.
    unsafe {
        let c = _mm256_loadu_si256(c.as_ptr().cast());
        let (low, high) = (_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c));
        let (low, high) = if TypeId::of::<T>() == TypeId::of::<f64>() {
            (_mm256_i32gather_pd::<8>(x.cast(), low), _mm256_i32gather_pd::<8>(x.cast(), high))
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            (_mm256_cvtps_pd(_mm_i32gather_ps::<4>(x.cast(), low)), _mm256_cvtps_pd(_mm_i32gather_ps::<4>(x.cast(), high)))
        } else { unreachable!() };
        _mm256_storeu_pd(out.as_mut_ptr(), low);
        _mm256_storeu_pd(out.as_mut_ptr().add(4), high);
    }
    out
}

/// `fetch(base, c)` reads the entries `base + c` of `x`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn multiply<T: Copy + Into<f64>>(
    task: &Task<T>, start: &[usize], col: &[u32], val: &[T], cast: impl Fn(f64) -> T, x: &[T], y: &mut [T],
    fetch: impl Fn(usize, &[u32; 8]) -> [f64; 8],
) {
    let (groups, last) = task.order.as_chunks::<8>();
    let (mut near, mut far, mut all, mut one) = (task.near.iter(), task.far.iter(), task.all.iter(), task.one.iter());
    let mut blocks = task.kind.iter().zip(&task.base);
    let rest = |r: u16, from: usize, s: f64| {
        let row = start[r as usize] + from..start[r as usize + 1];
        cast(col[row.clone()].iter().zip(&val[row]).fold(s, |s, (&c, &v)| s + v.into() * x[c as usize].into()))
    };
    for (rows, &(count, uneven)) in groups.iter().zip(&task.slices) {
        let mut s = [0.0; 8];
        for (&kind, &base) in blocks.by_ref().take(count as usize) {
            let base = base as usize;
            let x: [f64; 8] = match kind % SAME {
                RUN => x[base..base + 8].first_chunk::<8>().unwrap().map(|x| x.into()),
                NEAR => fetch(base, &near.next().unwrap().map(u32::from)),
                _ => fetch(0, far.next().unwrap()),
            };
            if kind < SAME { let v = all.next().unwrap(); for l in 0..8 { s[l] += v[l].into() * x[l] } }
            else { let v: f64 = (*one.next().unwrap()).into(); for l in 0..8 { s[l] += v * x[l] } }
        }
        if uneven { for l in 0..8 { y[rows[l] as usize] = rest(rows[l], count as usize, s[l]) } }
        else { for l in 0..8 { y[rows[l] as usize] = cast(s[l]) } }
    }
    for &r in last { y[r as usize] = rest(r, 0, 0.0) }
}
