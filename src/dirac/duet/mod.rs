//! Duet for CPUs: eight inputs per solve, a worker per core, four half steps per pass through memory. The checked,
//! public way to it is [`crate::dirac::solver::solve_mrhs_fast`].
//!
//! Write the even half of the clover system as `x = K x + c`. Duet repeats `S = c + K (a K S + (1 - a) S)` and then
//! adds `(1 + a K) S` to the answer. Nothing in that loop needs a sum over the lattice, so each worker follows its
//! neighbours only, and all four half steps of a pair run as one wave through time while their data is still in cache.
//! Between corrections the full equation is recomputed in double precision; only that can end a solve.
// Each unsafe function here states one contract for its whole body.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::dirac::mrhs::check_op_invariants;
use crate::dirac::op::{DiracOp, Spinor};
use crate::dirac::su3_unpack12;
use crate::pool::PerProcess;
use std::cell::RefCell;
use std::sync::atomic::Ordering::*;
use std::sync::{Mutex, TryLockError};

mod grid;
mod kernel;
mod team;
#[cfg(test)]
mod tests;
use self::grid::{Field, Grid, Near, CLOVER, LINKS, SITE};
use self::kernel::*;
use self::team::{pause, Counter, Team};

#[cfg(test)]
thread_local! {
    /// Makes a worker of this thread's next solve panic.
    pub(super) static FAIL_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Number of inputs solved side by side.
const WIDTH: usize = LANES;
type Lanes = [f64; WIDTH];

/// Most applications of K in one attempt. Quarks as light as the tuned ones took a few hundred in the tests; where
/// more than this would be needed, BiCGStab is the better bet.
const STEPS: usize = 2000;
/// Most that one correction can gain in single precision, in e-folds of the error like `Policy::rate`.
const REACH: f64 = 13.0;

/// How hard to push before checking.
#[derive(Clone, Copy)]
struct Policy {
    a: f32,
    /// Expected gain per pair of steps, in the first correction and in later ones. The first removes the easy part
    /// of the error, so later ones are slower.
    rate: [f64; 2],
}

impl Policy {
    /// Settings found on separate tuning fields for hopping parameters near 0.1205 (charm), 0.1327 (Em1) and
    /// 0.1362 (light).
    fn for_mass(m0: f64) -> Self {
        let (a, rate) = if m0 > -0.05 {
            (1.7, [1.3, 1.12])
        } else if m0 > -0.28 {
            (2.3, [0.33, 0.32])
        } else {
            (2.625, [0.165, 0.13])
        };
        Self { a, rate }
    }

    /// A smaller step size, for operators where the usual one diverges or crawls.
    fn careful(self) -> Self {
        Self { a: 0.6 * self.a, rate: [0.6 * self.rate[0], 0.6 * self.rate[1]] }
    }
}

/// What [`solve`] found.
pub struct Answers {
    /// Per input, `None` if Duet did not take it up or had no memory for it. Any answer may miss the tolerance or hold NaN; the caller checks.
    pub x: Vec<Option<Vec<Spinor>>>,
    pub corrections: usize,
    /// Applications of K, each on up to eight inputs.
    pub steps: usize,
    pub workers: usize,
}

/// How many workers a solve gets at most.
#[cfg(test)]
pub fn cores() -> usize {
    team::process_cores().len()
}

/// Solve for any number of finite inputs of `op.lat.vol` sites, with at most `threads` workers and `max_steps`
/// applications of K per group of eight.
///
/// # Panics
/// If memory for the tables is missing, a worker fails or `op` was tampered with. All workers have ended by then.
pub fn solve(op: &DiracOp, b: &[&[Spinor]], tol: f64, max_steps: usize, threads: usize) -> Answers {
    let mut out = Answers { x: b.iter().map(|_| None).collect(), corrections: 0, steps: 0, workers: 0 };
    if b.is_empty() || max_steps < 3 {
        return out;
    }
    // Two solves at once would put twice the workers on the CPUs, so the second one gets a single worker.
    static BUSY: PerProcess<Mutex<()>> = PerProcess::new();
    let alone = match BUSY.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(broken)) => Some(broken.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    };
    // One worker per core. All workers wait for each other, so one that loses its CPU to another program stops them
    // all: with a worker on every hardware thread, four busy programs made a small solve more than ten times slower.
    // A second worker per core gains a tenth at best.
    let cores = team::process_cores();
    let limit = if cores.is_empty() { threads } else { threads.min(cores.len()) };
    let limit = if alone.is_some() { limit } else { 1 };
    let workers = (2..=limit).rev().find(|&n| grid::split(op.lat.dims, n).is_some()).unwrap_or(1);
    let Some(mut solver) = Solver::new(op, &cores, workers) else {
        return out;
    };
    out.workers = workers;
    for (b, x) in b.chunks(WIDTH).zip(out.x.chunks_mut(WIDTH)) {
        let group = solver.solve(b, tol, max_steps);
        out.corrections += group.corrections;
        out.steps += group.steps;
        for (x, found) in x.iter_mut().zip(group.x) {
            *x = Some(found);
        }
    }
    out
}

struct Group {
    x: Vec<Vec<Spinor>>,
    corrections: usize,
    steps: usize,
}

/// Coefficients in one precision, by colour (0 even, 1 odd).
struct Coefficients<T> {
    links: [Field<T>; 2],
    /// Inverse clover term; the double precision copy holds the plain one on even sites.
    clover: [Field<T>; 2],
}

struct Solver<'a> {
    op: &'a DiracOp,
    grid: Grid,
    team: Team,
    progress: Vec<Counter>,
    /// Steps every worker has completed so far.
    clock: usize,
    single: Coefficients<f32>,
    double: Coefficients<f64>,
    sum: Field<f32>,
    rhs: Field<f32>,
    /// Outputs of the wave's inner stages.
    waves: [Field<f32>; 3],
    b: [Field<f64>; 2],
    /// Even half of the answer. The odd half follows from it.
    x: Field<f64>,
    odd: Field<f64>,
}

/// Slots of a short-lived field: the first two slices stay until the wave closes
/// around periodic time, the rest share three slots in turn.
const SLOTS: usize = 5;

/// Where a stage reads or writes: a field over all times, or the output of wave stage `.1`.
enum Place<'a, T> {
    Whole(&'a Field<T>),
    Short(&'a Field<T>, usize),
}
impl<T> Clone for Place<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Place<'_, T> {}

impl<T: Copy> Place<'_, T> {
    /// Slice `u` of `worker`, counting from the start of the wave in a lattice of `t` slices.
    #[inline(always)]
    fn at(self, worker: usize, u: usize, t: usize) -> *mut T {
        match self {
            Place::Whole(f) => f.at(worker, wrap(u, t)),
            Place::Short(f, first) => {
                let j = wrap(u - first, t);
                f.at(worker, if j < 2 { j } else { 2 + (j - 2) % 3 })
            }
        }
    }
}

#[inline(always)]
fn wrap(u: usize, t: usize) -> usize {
    if u >= t {
        u - t
    } else {
        u
    }
}

/// `out = w[0] * C * hop(src) + w[1] * extra` on one colour.
#[derive(Clone, Copy)]
struct Stage<'a> {
    parity: usize,
    src: Place<'a, f32>,
    extra: Option<Place<'a, f32>>,
    w: [f32; 2],
    out: Place<'a, f32>,
}

#[repr(align(64))]
struct Scratch<T>([T; SITE]);

/// Everything a neighbour sum needs on one slice.
struct Around<'a, T> {
    near: &'a [Near],
    ahead: *const T,
    behind: *const T,
    here: *const T,
    links: *const T,
    links_behind: *const T,
    links_here: *const T,
}

impl<T> Around<'_, T> {
    /// Pointers to the neighbours of site `i` and to the links that lead there.
    ///
    /// # Safety
    /// `i` is a site of this slice.
    #[inline(always)]
    unsafe fn site(&self, i: usize) -> ([*const T; 8], [*const T; 5]) {
        let n = self.near.get_unchecked(i);
        let s = |k: usize| self.here.add(n.spinor[k] as usize);
        let l = |k: usize| self.links_here.add(n.link[k] as usize);
        (
            [self.ahead.add(i * SITE), self.behind.add(i * SITE), s(0), s(1), s(2), s(3), s(4), s(5)],
            [self.links.add(i * LINKS), self.links_behind.add(i * LINKS), l(0), l(1), l(2)],
        )
    }
}

impl<'a> Solver<'a> {
    /// `None` without AVX2 and FMA, if the lattice has fewer than 8 time slices or cannot be split over the workers,
    /// or if memory is missing. `cores` are those of [`team::process_cores`].
    fn new(op: &'a DiracOp, cores: &[Vec<usize>], workers: usize) -> Option<Self> {
        check_op_invariants(op);
        if !crate::avx2_fma() || op.lat.dims[0] < 8 || !ordered(op) {
            return None;
        }
        let grid = Grid::new(op.lat.dims, workers)?;
        let g = &grid;
        let shade = &mut 0;
        let this = Self {
            single: Coefficients {
                links: [field(g, LINKS, g.t, shade)?, field(g, LINKS, g.t, shade)?],
                clover: [field(g, CLOVER, g.t, shade)?, field(g, CLOVER, g.t, shade)?],
            },
            double: Coefficients {
                links: [field(g, LINKS, g.t, shade)?, field(g, LINKS, g.t, shade)?],
                clover: [field(g, CLOVER, g.t, shade)?, field(g, CLOVER, g.t, shade)?],
            },
            sum: field(g, SITE, g.t, shade)?,
            rhs: field(g, SITE, g.t, shade)?,
            waves: [field(g, SITE, SLOTS, shade)?, field(g, SITE, SLOTS, shade)?, field(g, SITE, SLOTS, shade)?],
            b: [field(g, SITE, g.t, shade)?, field(g, SITE, g.t, shade)?],
            x: field(g, SITE, g.t, shade)?,
            odd: field(g, SITE, SLOTS, shade)?,
            team: Team::new(cores, workers),
            progress: (0..workers).map(|_| Counter::default()).collect(),
            clock: 0,
            op,
            grid,
        };
        this.load();
        Some(this)
    }

    /// Copy coefficients next to the worker that uses them, in the order it uses them,
    /// and let every worker touch the rest of its storage first.
    fn load(&self) {
        let (g, op) = (&self.grid, self.op);
        let lat = &op.lat;
        self.team.run(|me| {
            for parity in 0..2 {
                for t in 0..g.t {
                    for (i, lex) in g.sites(lat.dims, me, parity, t).enumerate() {
                        let id = lat.eo_of_lex[lex];
                        let mut links = [0.0f64; LINKS];
                        for (mu, out) in links.chunks_exact_mut(18).enumerate() {
                            let sign = link_sign(op, id, mu);
                            let u = su3_unpack12(&op.links12_f64[id * 4 + mu]);
                            for (v, u) in out.iter_mut().zip(u.as_flattened().as_flattened()) {
                                *v = sign * u;
                            }
                        }
                        let flat = |m: &crate::dirac::clover::CloverF64| {
                            let mut out = [0.0f64; CLOVER];
                            out[..12].copy_from_slice(m.d.as_flattened());
                            out[12..].copy_from_slice(m.u.as_flattened().as_flattened());
                            out
                        };
                        let inverse = flat(&op.clover_inv_f64[id]);
                        let exact = if parity == 0 { flat(&op.clover_f64[id]) } else { inverse };
                        let put = |f: &[Field<f64>; 2], v: &[f64]| {
                            // SAFETY: slot t and site i lie inside this worker's part.
                            unsafe { f[parity].at(me, t).add(i * v.len()).copy_from_nonoverlapping(v.as_ptr(), v.len()) }
                        };
                        put(&self.double.links, &links);
                        put(&self.double.clover, &exact);
                        let put = |f: &[Field<f32>; 2], v: &[f64]| {
                            for (k, &v) in v.iter().enumerate() {
                                // SAFETY: as above.
                                unsafe { f[parity].at(me, t).add(i * LINKS + k).write(v as f32) }
                            }
                        };
                        put(&self.single.links, &links);
                        put(&self.single.clover, &inverse);
                    }
                }
            }
            let len = g.h * SITE;
            // SAFETY: every slot below was sized by `new` and belongs to this worker.
            unsafe {
                for t in 0..g.t {
                    self.sum.at(me, t).write_bytes(0, len);
                    self.rhs.at(me, t).write_bytes(0, len);
                    for f in [&self.b[0], &self.b[1], &self.x] {
                        f.at(me, t).write_bytes(0, len);
                    }
                }
                for f in &self.waves {
                    f.at(me, 0).write_bytes(0, SLOTS * len);
                }
                self.odd.at(me, 0).write_bytes(0, SLOTS * len);
            }
        });
    }

    #[inline(always)]
    fn around<T: Copy>(&self, me: usize, u: usize, parity: usize, src: Place<T>, links: &[Field<T>; 2]) -> Around<'_, T> {
        let g = &self.grid;
        let t = wrap(u, g.t);
        let before = if t == 0 { g.t - 1 } else { t - 1 };
        Around {
            near: g.near(me, (t + parity) % 2),
            ahead: src.at(me, u + 1, g.t),
            behind: src.at(me, if u == 0 { g.t - 1 } else { u - 1 }, g.t),
            here: src.at(0, u, g.t),
            links: links[parity].at(me, t),
            links_behind: links[1 - parity].at(me, before),
            links_here: links[1 - parity].at(0, t),
        }
    }

    /// One slice of one stage. `u` counts slices from the start of the wave.
    ///
    /// # Safety
    /// The caller is worker `me`, and the wave order has made every source slice ready.
    #[inline(always)]
    unsafe fn slice(&self, me: usize, s: &Stage, u: usize, acc: &mut Scratch<f32>) {
        let t = self.grid.t;
        let around = self.around(me, u, s.parity, s.src, &self.single.links);
        let clover = self.single.clover[s.parity].at(me, wrap(u, t));
        let extra = s.extra.map_or(std::ptr::null_mut(), |p| p.at(me, u, t));
        let out = s.out.at(me, u, t);
        // The hop kernel leaves out the factor -1/2.
        let w = [-0.5 * s.w[0], s.w[1]];
        for i in 0..self.grid.h {
            let (src, links) = around.site(i);
            bismuth_ukr_duet_hop_f32(&src, &links, acc.0.as_mut_ptr());
            let y = if extra.is_null() { extra } else { extra.add(i * SITE) };
            bismuth_ukr_duet_clover_f32(acc.0.as_ptr(), clover.add(i * CLOVER), y, out.add(i * SITE), &w);
        }
    }

    /// Run a chain of stages as one wave: in step `w`, stage `s` works on slice `w - s`.
    /// Every stage needs its predecessor one slice ahead (own sites, same step) and
    /// level with it (neighbours' faces, previous step). Returns the new clock.
    ///
    /// # Panics
    /// If another worker has failed, instead of waiting for it.
    fn wave(&self, me: usize, start: usize, count: usize, mut stage: impl FnMut(usize, usize)) -> usize {
        let (t, steps) = (self.grid.t, self.ticks(count));
        for w in 0..steps {
            for &p in &self.grid.peers[me] {
                let mut spins = 0;
                while self.progress[p].0.load(Acquire) < start + w {
                    pause(&mut spins);
                    assert!(spins % 1024 != 0 || !self.team.failed(), "another solver thread panicked");
                }
            }
            for s in (w + 1).saturating_sub(t).div_ceil(2)..count.min(w / 2 + 1) {
                stage(s, w - s);
            }
            self.progress[me].0.store(start + w + 1, Release);
        }
        start + steps
    }

    /// `pairs` Duet pairs on `sum`, with `rhs` as the constant term.
    fn advance(&mut self, a: f32, pairs: usize) {
        let short = |s: usize| Place::Short(&self.waves[s], s);
        let (sum, rhs) = (Place::Whole(&self.sum), Some(Place::Whole(&self.rhs)));
        let stages = [
            Stage { parity: 1, src: sum, extra: None, w: [1.0, 0.0], out: short(0) },
            Stage { parity: 0, src: short(0), extra: Some(sum), w: [a, 1.0 - a], out: short(1) },
            Stage { parity: 1, src: short(1), extra: None, w: [1.0, 0.0], out: short(2) },
            Stage { parity: 0, src: short(2), extra: rhs, w: [1.0, 1.0], out: sum },
        ];
        let start = self.clock;
        #[cfg(test)]
        let fail = FAIL_NEXT.with(|fail| fail.get());
        self.team.run(|me| {
            #[cfg(test)]
            assert!(!(fail && me + 1 == self.progress.len()), "test: a worker fails");
            let mut now = start;
            let mut acc = Scratch([0.0f32; SITE]);
            for _ in 0..pairs {
                // SAFETY: `wave` keeps producers ahead of consumers; see its comment.
                now = self.wave(me, now, stages.len(), |s, u| unsafe { self.slice(me, &stages[s], u, &mut acc) });
            }
        });
        self.clock += pairs * self.ticks(stages.len());
    }

    /// Steps of a wave of `count` stages.
    fn ticks(&self, count: usize) -> usize {
        self.grid.t + 2 * (count - 1)
    }

    /// Read the inputs, times `scale`, and take their error at `x = 0`.
    /// Returns squared errors, squared norms and the largest entries.
    fn begin(&mut self, b: &[&[Spinor]], scale: &Lanes) -> [Lanes; 3] {
        let parts: Vec<_> = self.progress.iter().map(|_| Mutex::new([[0.0; WIDTH]; 3])).collect();
        let (start, t) = (self.clock, self.grid.t);
        self.team.run(|me| {
            let mut out = [[0.0; WIDTH]; 3];
            let mut acc = Scratch([0.0f64; SITE]);
            let odd = Place::Short(&self.odd, 1);
            // SAFETY: as in `advance`.
            self.wave(me, start, 3, |s, u| unsafe {
                match s {
                    0 => self.copy_in(me, wrap(u, t), b, scale, &mut out),
                    1 => self.odd_answer(me, u, true, odd, &mut acc),
                    _ => self.error(me, u, true, odd, &mut acc, &mut out[0]),
                }
            });
            *parts[me].lock().unwrap() = out;
        });
        self.clock += self.ticks(3);
        let mut all = [[0.0; WIDTH]; 3];
        for p in parts {
            let p = p.into_inner().unwrap();
            for l in 0..WIDTH {
                all[0][l] += p[0][l];
                all[1][l] += p[1][l];
                all[2][l] = p[2][l].max(all[2][l]);
            }
        }
        all
    }

    /// Add `(1 + a K) sum` to the answer (or start the answer with it), then recompute the
    /// full equation in double precision. Leaves the next right-hand side in `rhs` and
    /// `sum`. Returns the squared error per input.
    fn correct(&mut self, a: f32, fresh: bool) -> Lanes {
        let parts: Vec<_> = self.progress.iter().map(|_| Mutex::new([0.0; WIDTH])).collect();
        let start = self.clock;
        let g = &self.grid;
        let sum = Place::Whole(&self.sum);
        let (one, two) = (Place::Short(&self.waves[0], 0), Place::Short(&self.waves[1], 1));
        let one = Stage { parity: 1, src: sum, extra: None, w: [1.0, 0.0], out: one };
        let two = Stage { parity: 0, src: one.out, extra: Some(sum), w: [a, 1.0], out: two };
        self.team.run(|me| {
            let mut total = [0.0; WIDTH];
            let mut single = Scratch([0.0f32; SITE]);
            let mut double = Scratch([0.0f64; SITE]);
            let odd = Place::Short(&self.odd, 2);
            // SAFETY: as in `advance`; `x`, `sum` and `rhs` are written behind their last reader.
            self.wave(me, start, 4, |s, u| unsafe {
                match s {
                    0 => self.slice(me, &one, u, &mut single),
                    1 => {
                        self.slice(me, &two, u, &mut single);
                        add(two.out.at(me, u, g.t), self.x.at(me, wrap(u, g.t)), g.h * SITE, fresh);
                    }
                    2 => self.odd_answer(me, u, false, odd, &mut double),
                    _ => self.error(me, u, false, odd, &mut double, &mut total),
                }
            });
            *parts[me].lock().unwrap() = total;
        });
        self.clock += self.ticks(4);
        let mut all = [0.0; WIDTH];
        for p in parts {
            for (a, p) in all.iter_mut().zip(p.into_inner().unwrap()) {
                *a += p;
            }
        }
        all
    }

    /// # Safety
    /// The caller is worker `me` and nobody reads slice `t` of `b` yet.
    unsafe fn copy_in(&self, me: usize, t: usize, b: &[&[Spinor]], scale: &Lanes, out: &mut [Lanes; 3]) {
        let lat = &self.op.lat;
        let mut site = Scratch([0.0f64; SITE]);
        for parity in 0..2 {
            let to = self.b[parity].at(me, t);
            for (i, lex) in self.grid.sites(lat.dims, me, parity, t).enumerate() {
                let id = lat.eo_of_lex[lex];
                for (l, b) in b.iter().enumerate() {
                    for (k, v) in b[id].as_flattened().as_flattened().iter().enumerate() {
                        site.0[k * WIDTH + l] = *v;
                    }
                }
                square_and_scale(&mut site.0, scale, out);
                to.add(i * SITE).copy_from_nonoverlapping(site.0.as_ptr(), SITE);
            }
        }
    }

    /// `x_o = A_oo^-1 (b_o - D_oe x_e)` on one slice; `zero` means `x_e = 0`.
    ///
    /// # Safety
    /// As for [`Solver::slice`].
    unsafe fn odd_answer(&self, me: usize, u: usize, zero: bool, out: Place<f64>, acc: &mut Scratch<f64>) {
        let t = wrap(u, self.grid.t);
        let around = self.around(me, u, 1, Place::Whole(&self.x), &self.double.links);
        let (clover, b, out) = (self.double.clover[1].at(me, t), self.b[1].at(me, t), out.at(me, u, self.grid.t));
        for i in 0..self.grid.h {
            let (b, m, out) = (b.add(i * SITE).cast_const(), clover.add(i * CLOVER), out.add(i * SITE));
            let v = if zero {
                b
            } else {
                self.remainder(&around, i, b, acc);
                acc.0.as_ptr()
            };
            both(v, m, std::ptr::null(), out, &[1.0, 0.0]);
        }
    }

    /// `r = b_e - D_eo x_o - A_ee x_e` on one slice; stores `A_ee^-1 r` for the next correction.
    ///
    /// # Safety
    /// As for [`Solver::slice`].
    unsafe fn error(&self, me: usize, u: usize, zero: bool, odd: Place<f64>, acc: &mut Scratch<f64>, total: &mut Lanes) {
        let t = wrap(u, self.grid.t);
        let around = self.around(me, u, 0, odd, &self.double.links);
        let (clover, b, x) = (self.double.clover[0].at(me, t), self.b[0].at(me, t), self.x.at(me, t));
        let inverse = self.single.clover[0].at(me, t);
        let (rhs, sum) = (self.rhs.at(me, t), self.sum.at(me, t));
        let mut r = Scratch([0.0f64; SITE]);
        let mut small = Scratch([0.0f32; SITE]);
        for i in 0..self.grid.h {
            let k = i * SITE;
            self.remainder(&around, i, b.add(k), acc);
            let r = if zero {
                &acc.0
            } else {
                both(x.add(k), clover.add(i * CLOVER), acc.0.as_ptr(), r.0.as_mut_ptr(), &[-1.0, 1.0]);
                &r.0
            };
            shrink(r, &mut small.0, total);
            bismuth_ukr_duet_clover_f32(small.0.as_ptr(), inverse.add(i * CLOVER), std::ptr::null(), rhs.add(k), &[1.0, 0.0]);
            sum.add(k).copy_from_nonoverlapping(rhs.add(k), SITE);
        }
    }

    /// `acc = b - D src` at site `i`, without the clover term.
    ///
    /// # Safety
    /// `i` is a site of the slice of `around`, `b` points at a whole site and AVX2+FMA are present.
    #[inline(always)]
    unsafe fn remainder(&self, around: &Around<f64>, i: usize, b: *const f64, acc: &mut Scratch<f64>) {
        let (mut src, links) = around.site(i);
        bismuth_ukr_duet_hop_f64(&src, &links, acc.0.as_mut_ptr());
        for s in &mut src {
            *s = s.add(4);
        }
        bismuth_ukr_duet_hop_f64(&src, &links, acc.0.as_mut_ptr().add(4));
        add_half(b, &mut acc.0);
    }

    /// Write out both halves of the answer, divided by `scale`. Nothing if memory is missing.
    fn copy_out(&self, count: usize, scale: &Lanes) -> Vec<Vec<Spinor>> {
        let (g, lat) = (&self.grid, &self.op.lat);
        let mut out = Vec::new();
        for _ in 0..count {
            let mut x = Vec::new();
            if x.try_reserve_exact(lat.vol).is_err() {
                return Vec::new();
            }
            x.resize(lat.vol, Spinor::default());
            out.push(x);
        }
        struct Target(*mut f64);
        // SAFETY: workers write disjoint sites.
        unsafe impl Sync for Target {}
        let targets: Vec<_> = out.iter_mut().map(|v| Target(v.as_mut_ptr().cast())).collect();
        let targets = &targets;
        self.team.run(|me| {
            let acc = RefCell::new(Scratch([0.0f64; SITE]));
            for t in 0..g.t {
                // The wave is over: the first inner slot serves as a buffer for one slice.
                let odd = Place::Short(&self.odd, t);
                // SAFETY: `x` is complete, and each worker writes its own slot and sites. `new` found every id below
                // the volume and none twice.
                unsafe {
                    self.odd_answer(me, t, false, odd, &mut acc.borrow_mut());
                    for (parity, from) in [(0, self.x.at(me, t)), (1, odd.at(me, t, g.t))].iter().cloned() {
                        for (i, lex) in g.sites(lat.dims, me, parity, t).enumerate() {
                            let id = lat.eo_of_lex[lex];
                            for (l, target) in targets.iter().enumerate() {
                                for k in 0..24 {
                                    let v = *from.add(i * SITE + k * WIDTH + l);
                                    target.0.add(24 * id + k).write(v / scale[l]);
                                }
                            }
                        }
                    }
                }
            }
        });
        out
    }

    /// Solve up to eight finite inputs of the right length. `tol` is positive and finite.
    fn solve(&mut self, b: &[&[Spinor]], tol: f64, max_steps: usize) -> Group {
        assert!(b.len() <= WIDTH && b.iter().all(|b| b.len() == self.op.lat.vol));
        let mut group = Group { x: Vec::new(), corrections: 0, steps: 0 };
        let mut scale = [1.0; WIDTH];
        let [mut r, mut size, peak] = self.begin(b, &scale);
        // Keep single precision away from its limits. Powers of two keep this exact.
        if peak.iter().any(|&p| p != 0.0 && !(1e-12..=1e12).contains(&p)) {
            for (s, &p) in scale.iter_mut().zip(&peak) {
                if p > 0.0 {
                    *s = 2f64.powi(-(p.log2().floor() as i32).max(-1000).min(1000));
                }
            }
            let [again, norms, _] = self.begin(b, &scale);
            r = again;
            size = norms;
        }
        let relative = |r: Lanes| {
            let each = r.iter().zip(&size).map(|(r, b)| if *b > 0.0 { (r / b).sqrt() } else { r.sqrt() });
            each.fold(0.0, |m: f64, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.max(v) })
        };
        let start = relative(r);
        // Aim below the limit: the last correction must not miss it by a hair.
        let goal = 0.9 * tol;
        // In e-folds. The quotient itself can overflow.
        let above_goal = |error: f64| error.ln() - goal.ln();
        // `fresh`: no correction has written `x` since the last `begin`.
        let (mut error, mut fresh) = (start, true);
        let usual = Policy::for_mass(self.op.m0);
        for (attempt, policy) in [usual, usual.careful()].iter().enumerate() {
            // The second attempt goes on from where the first one stopped, unless that is NaN or worse than nothing.
            if attempt > 0 && !(error <= tol || error < 1.0) {
                // Too few steps are left for a correction from zero. Some columns may have a good answer already.
                if max_steps - group.steps < 3 {
                    break;
                }
                self.begin(b, &scale);
                error = start;
                fresh = true;
            }
            let (mut rate, mut taken) = (policy.rate[0], 0);
            while !(error <= tol) {
                let room = (STEPS - taken).min(max_steps - group.steps);
                // Split what is left evenly over as few corrections as single precision allows.
                let left = above_goal(error);
                let gain = left / (left / REACH).ceil();
                let pairs = ((gain / rate).ceil() as usize).max(1).min(room.saturating_sub(1) / 2);
                if pairs == 0 {
                    break;
                }
                self.advance(policy.a, pairs);
                let now = relative(self.correct(policy.a, fresh));
                let steps = 2 * pairs + 1;
                fresh = false;
                taken += steps;
                group.steps += steps;
                group.corrections += 1;
                let gained = (error / now).ln() / pairs as f64;
                let worse = !(now < error);
                // Trust what later corrections gain more than the policy, if they gain less.
                rate = if taken > steps { policy.rate[1].min(0.8 * gained) } else { policy.rate[1] };
                error = now;
                // Stop as well if the rest is out of reach at the pace just seen.
                if worse || above_goal(error) / gained > ((STEPS - taken) / 2) as f64 {
                    break;
                }
            }
        }
        // `error` is that of the worst column. The others may have come closer, so the caller judges each by itself.
        if error <= tol || !fresh {
            if fresh {
                // SAFETY: each worker clears its own part.
                self.team.run(|me| (0..self.grid.t).for_each(|t| unsafe { self.x.at(me, t).write_bytes(0, self.grid.h * SITE) }));
            }
            group.x = self.copy_out(b.len(), &scale);
        }
        group
    }
}

fn field<T: Copy>(g: &Grid, site: usize, slots: usize, shade: &mut usize) -> Option<Field<T>> {
    *shade += 1;
    Field::new(g, site, slots, *shade)
}

/// Whether the sites of `op` are numbered as `Lattice::new` does it, as far as memory safety depends on it: even
/// extents, and every number below the volume exactly once. The fields of [`DiracOp`] are public.
fn ordered(op: &DiracOp) -> bool {
    let lat = &op.lat;
    let mut seen = vec![false; lat.vol];
    lat.dims.iter().all(|&d| d > 0 && d % 2 == 0)
        && lat.dims.iter().try_fold(1usize, |v, &d| v.checked_mul(d)) == Some(lat.vol)
        && lat.eo_of_lex.len() == lat.vol
        && lat.eo_of_lex.iter().all(|&id| id < lat.vol && !std::mem::replace(&mut seen[id], true))
}

/// Sign of the link leaving site `id` in direction `mu`: -1 across the time border of an
/// antiperiodic lattice, 0 where an open border cuts it.
fn link_sign(op: &DiracOp, id: usize, mu: usize) -> f64 {
    // Bits as documented at `DiracOp::t_wrap`; 4 and 8 occur with open borders only.
    let here = op.t_wrap[id];
    let to = op.lat.fwd[id][mu] + if id < op.lat.half { op.lat.half } else { 0 };
    let cut = here & 4 != 0 || op.t_wrap[to] & 4 != 0 || (mu == 0 && here & 8 != 0);
    if cut {
        0.0
    } else if mu == 0 && here & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// The double precision clover kernel on all eight lanes.
///
/// # Safety
/// As for the kernel, with whole sites at `v`, `y` and `out`.
#[inline(always)]
unsafe fn both(v: *const f64, m: *const f64, y: *const f64, out: *mut f64, w: &[f64; 2]) {
    bismuth_ukr_duet_clover_f64(v, m, y, out, w);
    let y = if y.is_null() { y } else { y.add(4) };
    bismuth_ukr_duet_clover_f64(v.add(4), m, y, out.add(4), w);
}

/// `acc = b + acc / 2`
///
/// # Safety
/// AVX2+FMA, and `b` points at a whole site.
#[target_feature(enable = "avx2,fma")]
unsafe fn add_half(b: *const f64, acc: &mut [f64; SITE]) {
    for (k, a) in acc.iter_mut().enumerate() {
        *a = 0.5f64.mul_add(*a, *b.add(k));
    }
}

/// Round to single precision and add up squares per lane.
///
/// # Safety
/// AVX2+FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn shrink(r: &[f64; SITE], out: &mut [f32; SITE], total: &mut Lanes) {
    for (row, out) in r.chunks_exact(WIDTH).zip(out.chunks_exact_mut(WIDTH)) {
        for l in 0..WIDTH {
            out[l] = row[l] as f32;
            total[l] += row[l] * row[l];
        }
    }
}

/// Note squares and the largest entry per lane, after scaling.
///
/// # Safety
/// AVX2+FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn square_and_scale(site: &mut [f64; SITE], scale: &Lanes, out: &mut [Lanes; 3]) {
    for row in site.chunks_exact_mut(WIDTH) {
        for l in 0..WIDTH {
            row[l] *= scale[l];
            out[1][l] += row[l] * row[l];
            out[2][l] = if row[l].abs() > out[2][l] { row[l].abs() } else { out[2][l] };
        }
    }
}

/// `x = z` or `x += z`
///
/// # Safety
/// AVX2+FMA, and `z` and `x` point at `n` numbers each that do not overlap.
#[target_feature(enable = "avx2,fma")]
unsafe fn add(z: *const f32, x: *mut f64, n: usize, fresh: bool) {
    if fresh {
        for k in 0..n {
            *x.add(k) = *z.add(k) as f64;
        }
    } else {
        for k in 0..n {
            *x.add(k) += *z.add(k) as f64;
        }
    }
}
