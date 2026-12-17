use super::history::Direction;
use super::vector::norm;
use super::*;
use crate::dirac::solver::{solve_mrhs_bicgstab, true_rel_residual};
use std::collections::VecDeque;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Local dimensions in [t, x, y, z] order. Non-tiling shapes fall back.
    pub shape: [usize; 4],
    /// Upper bound on alternating region sweeps for one correction.
    pub cycles: usize,
    pub local_iters: usize,
    /// Jointly minimize error in each group of four adjacent inputs.
    pub shared: bool,
    /// Project onto the previous verified tile and its late direction.
    pub recycle: bool,
    /// Trial budget per tile. The fallback has its own 1500-apply limit.
    pub max_steps: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            shape: [4; 4],
            cycles: 12,
            local_iters: 3,
            shared: true,
            recycle: true,
            max_steps: 128,
        }
    }
}

#[derive(Default, Debug)]
pub struct Report {
    pub steps: usize,
    pub sweeps: usize,
    pub restarts: usize,
    pub history_checked: usize,
    pub history_used: usize,
    pub fallback: bool,
    pub fallback_matvecs: usize,
    pub profile: Profile,
    pub local_s: f64,
    pub projection_s: f64,
    pub worst: f64,
    pub converged: bool,
}

/// Reuse geometry and bounded history only for this exact operator.
/// Each tile contains one or two groups of up to four related sources.
pub struct Solver<'a> {
    op: &'a DiracOp,
    patches: Option<Patches<'a>>,
    cfg: Config,
    responses: Option<Direction>,
    slow: Option<Direction>,
}

fn peak(b: &[Spinor]) -> f64 {
    let mut m = f64::MIN_POSITIVE;
    for &v in b.iter().flatten().flatten().flatten() {
        if !v.is_finite() {
            return f64::NAN;
        }
        m = m.max(v.abs());
    }
    m
}

fn verify(op: &DiracOp, x: &[Vec<Spinor>], b: &[Vec<Spinor>]) -> f64 {
    let mut errors = vec![0.; b.len()];
    parallel(errors.iter_mut().enumerate(), |(j, v)| {
        *v = true_rel_residual(op, &x[j], &b[j]);
    });
    if errors.iter().all(|v| v.is_finite()) {
        errors.into_iter().fold(0., f64::max)
    } else {
        f64::INFINITY
    }
}

impl<'a> Solver<'a> {
    pub fn new(op: &'a DiracOp, cfg: Config) -> Self {
        let fits = cfg
            .shape
            .iter()
            .zip(op.lat.dims)
            .all(|(&s, d)| s >= 2 && s % 2 == 0 && d % s == 0);
        let eligible =
            fits && has_avx2_fma() && cfg.cycles > 0 && cfg.local_iters > 0 && cfg.max_steps > 0;
        Self {
            op,
            cfg,
            patches: eligible.then(|| Patches::new(op, cfg.shape)),
            responses: None,
            slow: None,
        }
    }

    /// Build a small problem that can be reused for this exact operator.
    /// Use eight or twelve probes. If requested, seed four with late
    /// directions from a previously verified solve. A failed request
    /// leaves the existing preconditioner untouched.
    pub fn enable_two_grid(&mut self, vectors: usize, seed_from_history: bool) -> bool {
        let _timer = crate::supervisor::monitor::enter("krylov.enable_two_grid");
        let Some(p) = self.patches.as_mut() else {
            return false;
        };
        if !matches!(vectors, 8 | 12) {
            return false;
        }
        let seed = if seed_from_history {
            let Some(d) = &self.slow else {
                return false;
            };
            Some(d.z.as_slice())
        } else {
            None
        };
        let Some(g) = coarse::Grid::build(p, vectors, seed) else {
            return false;
        };
        p.grid = Some(g);
        self.reset();
        true
    }

    /// Build a reduced grid, apply it once to improve the global probes
    /// and rebuild at the same rank. No user sources or saved answers are
    /// used. A failed request does not replace the previous grid.
    pub fn enable_adaptive_grid(&mut self, vectors: usize) -> Result<(), &'static str> {
        if !matches!(vectors, 8 | 12) {
            return Err("expected eight or twelve probes");
        }
        let p = self
            .patches
            .as_mut()
            .ok_or("unsupported patch configuration")?;
        p.grid = Some(coarse::Grid::adaptive(p, vectors)?);
        self.reset();
        Ok(())
    }

    /// Apply incoming faces as the receiving region starts work. Reject
    /// same-color wraps: those require a separate exchange barrier.
    pub fn enable_fused_exchange(&mut self) -> bool {
        let Some(p) = self.patches.as_mut() else {
            return false;
        };
        if p.blocks.iter().any(|b| !b.receive[b.color].is_empty()) {
            return false;
        }
        let n = p.face.len();
        p.inbox.get_or_insert_with(|| vec![ZERO; n]);
        true
    }

    /// Eliminate odd regions. On failure report the setup reason and leave
    /// the existing grid intact. Call after each successful grid rebuild.
    pub fn enable_grid_schur(&mut self) -> Result<(), &'static str> {
        let p = self
            .patches
            .as_mut()
            .ok_or("unsupported patch configuration")?;
        p.grid.as_mut().ok_or("no coarse grid")?.reduce(&p.blocks)
    }

    /// Consult the grid only on the first actual correction of each restart.
    /// Rebuilding the grid restores the default (every correction).
    pub fn set_grid_restart_only(&mut self, enabled: bool) -> bool {
        let Some(g) = self.patches.as_mut().and_then(|p| p.grid.as_mut()) else {
            return false;
        };
        g.restart_only = enabled;
        true
    }

    /// Diagnostic only: include the cost of checking each small solve in coarse_s.
    pub fn set_grid_diagnostics(&mut self, enabled: bool) -> bool {
        let Some(g) = self.patches.as_mut().and_then(|p| p.grid.as_mut()) else {
            return false;
        };
        g.diagnostics = enabled;
        true
    }

    /// Maximum number of earlier corrections retained within a solve.
    pub fn set_window(&mut self, width: usize) -> bool {
        let Some(p) = self.patches.as_mut() else {
            return false;
        };
        if !matches!(width, 2 | 4 | 8) {
            return false;
        }
        p.window = width;
        true
    }

    /// Discard previous answers, keeping operator-specific setup.
    pub fn reset(&mut self) {
        self.responses = None;
        self.slow = None;
    }

    /// Solve in tiles of eight. For long streams pass consecutive tiles
    /// separately to avoid storing every returned answer at once.
    /// Check `converged` before using the result. A failed trial retries
    /// from zero; a failed fallback or malformed input returns no answers.
    pub fn solve(&mut self, b: &[Vec<Spinor>], tol: f64) -> (Vec<Vec<Spinor>>, Report) {
        let _timer = crate::supervisor::monitor::enter("krylov.solve");
        if !tol.is_finite() || tol <= 0. || b.iter().any(|u| u.len() != self.op.lat.vol) {
            self.reset();
            return (Vec::new(), Report::failed());
        }
        let mut results = Vec::with_capacity(b.len());
        let mut total = Report {
            converged: true,
            ..Report::default()
        };
        for tile in b.chunks(8) {
            let (x, info) = self.solve_tile(tile, tol);
            total.steps += info.steps;
            total.sweeps += info.sweeps;
            total.restarts += info.restarts;
            total.history_checked += info.history_checked;
            total.history_used += info.history_used;
            total.fallback |= info.fallback;
            total.fallback_matvecs += info.fallback_matvecs;
            total.profile.merge(info.profile);
            total.local_s += info.local_s;
            total.projection_s += info.projection_s;
            total.worst = total.worst.max(info.worst);
            if !info.converged {
                total.converged = false;
                return (Vec::new(), total);
            }
            results.extend(x);
        }
        (results, total)
    }

    fn solve_tile(&mut self, b: &[Vec<Spinor>], tol: f64) -> (Vec<Vec<Spinor>>, Report) {
        let n = self.op.lat.vol;
        let mut info = Report::default();
        let scale = Instant::now();
        let mut scales = vec![0.; b.len()];
        parallel(scales.iter_mut().enumerate(), |(j, s)| *s = peak(&b[j]));
        if scales.iter().any(|v| !v.is_finite()) {
            self.reset();
            return (Vec::new(), Report::failed());
        }
        if let Some(patches) = &mut self.patches {
            patches.profile = Profile::default();
            patches.profile.scale_s = scale.elapsed().as_secs_f64();
            let (x, norms, last) = iterate(
                patches,
                b,
                tol,
                &scales,
                self.cfg,
                [&self.responses, &self.slow],
                &mut info,
            );
            info.profile = patches.profile;
            let check = Instant::now();
            info.worst = verify(self.op, &x, b);
            info.profile.verify_s = check.elapsed().as_secs_f64();
            if info.worst <= tol {
                info.converged = true;
                if self.cfg.recycle && norms.iter().any(|&v| v > 0.) {
                    let responses = self.responses.get_or_insert_with(|| Direction::new(n));
                    if !responses.learn(&patches.ids, b, &x, &scales, &norms) {
                        self.responses = None;
                    }
                    self.slow = last;
                }
                return (x, info);
            }
        }
        self.reset();
        info.fallback = true;
        let (x, stats) = solve_mrhs_bicgstab(self.op, b, tol, 1500);
        info.fallback_matvecs = stats.inner_matvecs;
        info.worst = verify(self.op, &x, b);
        info.converged = stats.converged && info.worst <= tol;
        (x, info)
    }
}

impl Report {
    fn failed() -> Self {
        Self {
            worst: f64::INFINITY,
            ..Self::default()
        }
    }
}

// Recompute the full defect in f64 after each short inner solve.
// Only a bounded window of preceding directions survive within each restart, so both
// storage and work per step stay bounded independent of iteration count.
fn iterate(
    patches: &mut Patches<'_>,
    b: &[Vec<Spinor>],
    tol: f64,
    scales: &[f64],
    cfg: Config,
    saved: [&Option<Direction>; 2],
    info: &mut Report,
) -> (Vec<Vec<Spinor>>, Vec<f64>, Option<Direction>) {
    let n = patches.ids.len();
    let init = Instant::now();
    let op = patches.op;
    let mut x = vec![vec![[[[0.; 2]; 3]; 4]; n]; b.len()];
    let mut defects = x.clone();
    let mut norms = vec![0.; b.len()];
    let mut sizes = norms.clone();
    let mut r = vec![ZERO; n];
    let mut delta = vec![ZERO; n];
    let mut basis = VecDeque::<Direction>::new();
    let mut spare = Vec::new();
    let mut last = None;
    patches.profile.workspace_s += init.elapsed().as_secs_f64();
    for restart in 0..12 {
        let defect_clock = Instant::now();
        let parts = defects.iter_mut().zip(&mut sizes).zip(&mut norms);
        parallel(parts.enumerate(), |(j, ((defect, size), bn))| {
            if restart != 0 {
                op.apply_full(&x[j], defect);
            }
            let mut err = 0.;
            for (dst, &src) in defect
                .iter_mut()
                .flatten()
                .flatten()
                .flatten()
                .zip(b[j].iter().flatten().flatten().flatten())
            {
                *dst = src / scales[j] - *dst;
                err += *dst * *dst;
            }
            *size = err.sqrt();
            if restart == 0 {
                *bn = *size;
            }
            if *size <= 0.9 * tol * *bn {
                *size = 0.;
            }
        });
        patches.profile.defect_s += defect_clock.elapsed().as_secs_f64();
        if sizes.iter().any(|v| !v.is_finite())
            || sizes.iter().all(|&s| s == 0.)
            || info.steps >= cfg.max_steps
        {
            break;
        }
        info.restarts += 1;
        let packing = Instant::now();
        let ids = &patches.ids;
        parallel(
            r.chunks_mut(128).zip(delta.chunks_mut(128)).enumerate(),
            |(i, (part, d))| {
                d.fill(ZERO);
                for (site, &id) in part.iter_mut().zip(&ids[i * 128..]) {
                    *site = ZERO;
                    for l in 0..b.len() {
                        if sizes[l] == 0. {
                            continue;
                        }
                        for (row, &v) in site
                            .iter_mut()
                            .zip(defects[l][id].iter().flatten().flatten())
                        {
                            row[l] = (v / sizes[l]) as f32;
                        }
                    }
                }
            },
        );
        patches.profile.pack_s += packing.elapsed().as_secs_f64();
        let done = |rho: [f64; 8]| {
            (0..b.len()).all(|j| {
                sizes[j] == 0. || rho[j] < 2e-5 || rho[j] * sizes[j] < tol * 0.6 * norms[j]
            })
        };
        let start = Instant::now();
        let mut predicted = false;
        for old in saved.into_iter().flatten() {
            info.history_checked += 1;
            if old.project(&mut r, &mut delta, true, false, true) {
                info.history_used += 1;
                predicted = true;
            }
        }
        let mut ready = predicted && done(norm(&r));
        let goal = std::array::from_fn(|l| {
            if l >= sizes.len() || sizes[l] == 0. {
                0.
            } else {
                (tol * 0.5 * norms[l] / sizes[l]).max(1.7e-5)
            }
        });
        info.projection_s += start.elapsed().as_secs_f64();
        for correction in 0..16 {
            if ready || info.steps >= cfg.max_steps {
                break;
            }
            let clock = Instant::now();
            let mut w = spare.pop().unwrap_or_else(|| Direction::new(n));
            patches.profile.direction_s += clock.elapsed().as_secs_f64();
            info.sweeps += patches.apply(
                &r,
                &mut w.z,
                &mut w.image,
                cfg.cycles,
                cfg.local_iters,
                Some(goal),
                correction == 0,
            );
            info.local_s += clock.elapsed().as_secs_f64();
            info.steps += 1;
            let clock = Instant::now();
            patches.profile.old_directions += basis.len();
            for old in &basis {
                old.project(&mut w.image, &mut w.z, cfg.shared, true, false);
            }
            patches.profile.orthogonalize_s += clock.elapsed().as_secs_f64();
            if w.factor(cfg.shared) == 0 {
                info.projection_s += clock.elapsed().as_secs_f64();
                break;
            }
            w.project(&mut r, &mut delta, cfg.shared, false, false);
            if basis.len() == patches.window {
                spare.push(basis.pop_front().unwrap());
            }
            basis.push_back(w);
            ready = done(norm(&r));
            info.projection_s += clock.elapsed().as_secs_f64();
        }
        if basis.is_empty() && !predicted {
            break;
        }
        let scatter = Instant::now();
        parallel(x.iter_mut().enumerate(), |(l, out)| {
            if sizes[l] == 0. {
                return;
            }
            for (&id, site) in patches.ids.iter().zip(&delta) {
                for (v, row) in out[id].iter_mut().flatten().flatten().zip(site) {
                    *v += sizes[l] * row[l] as f64;
                }
            }
        });
        patches.profile.scatter_s += scatter.elapsed().as_secs_f64();
        // The end of the first cycle is dominated by harder-to-remove
        // error. Keep it as a candidate, not an unconditional correction.
        if cfg.recycle && restart == 0 {
            last = basis.pop_back();
            if let Some(w) = &mut last {
                if !cfg.shared && w.factor(true) == 0 {
                    last = None;
                }
            }
        }
        spare.extend(basis.drain(..));
    }
    let unscale = Instant::now();
    parallel(x.iter_mut().enumerate(), |(l, out)| {
        for v in out.iter_mut().flatten().flatten().flatten() {
            *v *= scales[l];
        }
    });
    patches.profile.unscale_s += unscale.elapsed().as_secs_f64();
    let release = Instant::now();
    drop((spare, basis, delta, r, sizes, defects));
    patches.profile.release_s += release.elapsed().as_secs_f64();
    (x, norms, last)
}

impl Solver<'_> {
    /// Build one source slice, grouping spins of the same spatial vector.
    /// Each answer is checked before projection. On failure discard the
    /// entire slice rather than exposing a partially computed table.
    pub fn perambulator_slice(
        &mut self,
        basis: &crate::dirac::distill::DistillationBasis,
        t_src: usize,
        tol: f64,
    ) -> Result<Vec<Vec<crate::dirac::C64>>, Report> {
        let _timer = crate::supervisor::monitor::enter("krylov.perambulator_slice");
        let lat = &self.op.lat;
        if t_src >= lat.dims[0]
            || basis.lt != lat.dims[0]
            || basis.v3 != lat.vol / lat.dims[0]
            || basis.vecs.len() != basis.lt
            || basis.n_ev == 0
            || basis.n_ev > 3 * basis.v3
            || basis.vecs.iter().any(|v| {
                v.len() != 3 * basis.v3 * basis.n_ev || v.iter().flatten().any(|x| !x.is_finite())
            })
        {
            self.reset();
            return Err(Report::failed());
        }
        crate::dirac::distill::stream_slice(self.op, basis, t_src, 8, true, |b| {
            let (x, info) = self.solve(b, tol);
            if info.converged {
                Ok(x)
            } else {
                Err(info)
            }
        })
    }
}
