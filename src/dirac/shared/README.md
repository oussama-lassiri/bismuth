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
probes with late corrections; this is a separate experiment. Successful
setup clears previous answers. `reset()` clears history but retains the
grid. Construct a new solver to change the operator or disable the grid.

`report.profile` splits local time into small solves, transfers including
the full image, region work, face exchange and internal norm checks.
Times are seconds summed over the input tiles. Mean and maximum chunk
times are parts of region time, not additional costs. Chunk differences
measure uneven work, not necessarily waiting by a particular thread.
Costs outside these timers include allocation and copying. Count setup
and any fallback, and compare the same verified results, not step counts.
