# Bismuth review checks

Report a finding only when you can identify a failing input or execution
order, the changed code responsible, and the observable wrong result.
Prioritize wrong answers, false success, invalid memory access and hangs.
Do not report a theoretical optimization as a correctness defect.

- **Numerics.** Trace one invalid lane through the whole call. A NaN can
  disappear in a maximum or pass a negated comparison. Check finiteness
  before reduction, deactivation, tolerance checks and file validation.
  Check every returned column on the original equation after unscaling.
  Include zero, tiny and mixed-scale inputs, and exhausted iterations.
- **Accuracy.** A small residual does not prove a matrix is nonsingular.
  Test a singular matrix changed by rounding. For complex arithmetic,
  check cancellation in each component and mixed scales within a matrix.
- **Concurrency.** Delay a worker after it publishes progress. Can a
  stale store roll back the frontier? Check wrapped odd block counts,
  tail lanes, partial tiles and GPU barriers reached by inactive workers.
  A buffer must outlive the last asynchronous read or write, not just launch.
- **FFI.** Check zero multipliers, zero sizes, leading dimensions, stride,
  defined triangles, aliasing and allocation failure. A caught panic must
  not look like success. Check CPU feature dispatch before entering SIMD.
- **Physics.** Compare boundary signs, parity, mass normalization, layout
  and spin conventions across every operator and the independent checker.
- **Benchmarks.** Count setup, packing, transfers, reconstruction and
  verification at matching boundaries. Flag hidden retries, fallback,
  a missing competitive configuration, stale builds, unsupported group
  attribution (see [baseline rules](comparisons/BASELINES.md)),
  dropped cases or averaging that masks one bad result. Ask for the
  concrete before/after workload when a full-sized copy enters a hot path.

Include a concrete failing input or execution order, and note when existing
tests do not cover it. Do not flag intentional controls, old untouched code or
formatting unless the change breaks a documented contract.
