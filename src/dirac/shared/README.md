# Experimental CPU solver for related sources

This is an opt-in Rust path. The default `solve_mrhs_bicgstab`, C/Fortran
interfaces, and existing `build_perambulator_slice` calls do not select it.
The public entry point is `bismuth::dirac::mrhs::shared`.

```rust
use bismuth::dirac::mrhs::shared::{Config, Solver};

let mut solver = Solver::new(&op, Config::default());
for inputs in sources.chunks(8) {
    let (answers, report) = solver.solve(inputs, 1e-10);
    assert!(report.converged);
    // Consume this tile before starting the next one.
    consume(answers);
}
let tables = solver.perambulator_slice(&basis, t_src, 1e-10)?;
```

- Keep the same solver while the operator stays fixed. The borrow prevents
  changing mass, gauge or boundary conditions under a live workspace.
  Call `reset()` to discard learned directions but retain geometry.
- Put the four spins of one spatial vector in consecutive slots. A tile
  has two independent groups of four. The slice helper makes that change
  in traversal order and returns ordinary spin-major columns. It accepts
  an odd number of spatial vectors and rejects an invalid basis.
- `solve` tiles larger inputs itself. To bound **output** memory as well,
  feed eight at a time or use the slice helper. Empty inputs succeed.
  Invalid or uncertified input returns no answers and a failed report.
  Failure anywhere in a slice returns an error, not a partial table.
- `Config::default()` requests blocks of 4×4×4×4, up to 12 sweeps and
  three local steps. A trial has at most 128 correction steps per tile.
  Missing AVX2/FMA, unsuitable geometry or a failed accuracy check invokes
  the existing batch solver from zero, with its own 1500-apply budget.
  Reports list that work separately. No global mutable cache is used.

## What is shared?

1. Cache directed edges and coefficients per region. Do local even/odd
   corrections side by side for eight inputs; exchange only faces in two
   phases. Same-color neighbours are safe on odd block counts. A zero
   local defect also clears old outgoing data. End a sweep sequence early
   only if every active lane is within its local budget.
2. Keep the two previous correction/image pairs, not a growing basis.
   In each group solve a small complex least-squares problem using pivoted
   orthogonalization. Drop dependent directions. Apply the transform to
   the small coefficient matrix, not to entire fields. `shared=false`
   switches to independent within-tile corrections.
3. With `recycle=true`, save normalized responses from the previous
   verified tile and a late correction from its first cycle. Test these at
   restart, using them only when the predicted decrease in squared error
   reaches 1% of the starting normalized error for at least one lane.
   This threshold is a cost heuristic, not a convergence test. It can miss
   useful directions or cost more than it saves. For an independent control
   turn **both** sharing and recycling off.
4. Recompute the full equation in double precision at restarts and check
   the returned, unscaled answer for each input at the requested tolerance.
   No local estimate, projected error or average can certify the output.

Memory is bounded in the length of the stream, but each packed field
uses 768 bytes per site. One field is 486 MiB on 48×24³. Account for
both processes when running the two-team experiment. A speed result on
one generated grid is not a reason to route production jobs automatically.

Run focused tests from the project root:
`cargo test --release --manifest-path core/Cargo.toml dirac::mrhs::shared -- --test-threads=1`.

## Optional two-level correction for long streams

Use one solver for one fixed operator. This example tests a candidate for
Light, not an automatic choice for other masses or computers:

```rust
let cfg = Config {
    cycles: 4, local_iters: 3, recycle: false, ..Config::default()
};
let mut solver = Solver::new(&op, cfg);
if solver.set_window(4) && solver.enable_two_grid(12, false) {
    // Reuse the solver across the stream. Include construction in cold time.
}
let (answers, report) = solver.solve(inputs, 1e-10);
assert!(report.converged);
```

The optional setup smooths 8 or 12 trial vectors on the same regions,
splits the two spin pairs, and discards dependent columns during two-pass
orthogonalization. It constructs the projected full operator in batches
of eight. Each correction approximately solves the small problem for
eight inputs at once (at most 16 steps), lifts it to the full grid, and
repairs the remaining error locally. Only the original full equation
checked on each returned answer can certify convergence.

`set_window` accepts 2 (default), 4 or 8 previous corrections. Each
additional pair may cost 972 MiB per team at 48×24³. Enabling a grid
does not change the local pass cap or the window. An unsupported request
returns false and leaves existing setup intact. With recycling enabled,
after a verified solve `enable_two_grid(12, true)` can seed four of the
probes with late corrections; this is a separate experiment. A probe whose
lane had no source in that solve keeps its random start. Successful
setup clears previous answers. `reset()` clears history but retains the
grid. Construct a new solver to change the operator or disable the grid.

`report.profile` splits local time into small solves, transfers including
the full image, region work, face exchange and internal norm checks.
Times are seconds summed over the input tiles. Mean and maximum chunk
times are parts of region time, not additional costs. Chunk differences
measure uneven work, not necessarily waiting by a particular thread.
Costs outside these timers include allocation and copying. Count setup
and any fallback, and compare the same verified results, not step counts.

### Optional Light experiments (CPU264)

The default algorithms and the final full-equation test are unchanged.
For the reduced-grid trial use a solver with four sweeps, three local steps,
no recycling and four retained directions:

```rust,ignore
let cfg = Config { cycles: 4, local_iters: 3, recycle: false, ..Config::default() };
let mut solver = Solver::new(&op, cfg);
assert!(solver.set_window(4));
assert!(solver.enable_two_grid(12, false));
solver.enable_grid_schur().expect("required for this experiment");
let (x, report) = solver.solve(&inputs, 1e-10);
assert!(report.converged && !report.fallback);
```

The check above is for a benchmark: an application may handle the error
and keep the plain grid. For each region write the small equation as
`D x + H y = b` where `y` is the opposite color. Form `u = inv(D)b` and
`T = -inv(D)H`. Solve `(I - Te To) xe = ue + Te uo` then recover
`xo = uo + To xe`. Inversion and link products use double precision at
setup; the stored correction is single precision. Reject one-color
layouts, nonzero same-color links, singular blocks (including discarded
probe columns), nonfinite blocks and blocks whose infinity norm times
the inverse norm times single-precision epsilon exceeds 0.001. The error
message identifies the failed check. The original matrix remains intact.

* `set_grid_restart_only(true)` applies the map on the first correction of
  a restart only. Other corrections still repair regions. Rebuilding the
  grid resets this switch, reduction and diagnostics.
* `set_grid_diagnostics(true)` recomputes the original small equation in
  double precision from the stored coefficients after reconstruction.
  `coarse_checks`, `coarse_misses` and `coarse_worst` count active columns,
  misses of the 2% work goal and worst relative error. `coarse_at_limit`
  counts calls at 16 steps, not misses. The check is included in
  `coarse_s`; never rank diagnostic timings.
* `enable_fused_exchange()` is independent of the map. It returns false on
  same-color edges or unavailable patches. A second face buffer (about
  456 MiB per team for periodic 48×24³ with 4⁴ regions) lets a worker read
  the preceding color as it begins a region. Remaining updates are flushed
  before each norm check and exit. Compare `interior_s + exchange_s`, not
  exchange alone. `exchange_passes` counts stand-alone exchange loops;
  `face_bytes` counts outgoing site bytes, including zeroed sites. Neither
  measures cache misses or physical memory traffic.

### Where the time goes (CPU265)

For an accepted non-recycling tile with no fallback, record solve-call
time externally. Use these non-overlapping groups, in seconds:

* Inside `local_s`: `direction_s` gets/reuses the two correction
  buffers, `copy_s` copies the input residual, `clear_s` clears the
  direction on a non-grid step, and `image_s` computes the final image
  from the change in residual. Also count `interior_s`, `exchange_s`,
  `norm_s`, `transfer_s`, and `coarse_s` once.
* Inside `projection_s`: `orthogonalize_s` is the part spent removing
  earlier directions. `old_directions` counts those attempts, not the
  nominal window times the number of steps. Every restart empties the
  window. Do not add these seconds to `projection_s`.
* Outside both: `scale_s` scans sources, `workspace_s` initializes
  storage, `defect_s` forms and measures the double-precision residual
  (no matrix multiply on the initial pass), `pack_s` prepares the inner
  tile, `scatter_s` applies corrections, `unscale_s` restores source
  scale, `release_s` frees scratch, and `verify_s` checks the returned
  answers on the original equation. These are elapsed times including
  any synchronization in that operation, not CPU utilization or wait
  measurements. Report the remainder; do not label it as idle time.
  History fitting and fallback time are not covered by this decomposition.

`solver.enable_adaptive_grid(12)` is an alternative to building the grid
then calling `enable_grid_schur()`. The initial reduced map helps solve
one approximate inverse step on each original smoothed global probe,
followed by four local sweeps. Rebuild the map from the improved samples,
keeping the same number of columns. Both setups count toward elapsed
time. This adds temporary storage during setup (two extra full packed
fields for twelve global probes). It uses neither the measured right-hand
sides nor earlier answers. An unsuccessful setup leaves the existing
grid and history intact; successful setup clears history and resets grid
options. A new solver is required for a different operator.
