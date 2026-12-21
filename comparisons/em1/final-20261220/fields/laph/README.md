# laph: LapH / distillation eigenvectors (APE-smeared 3D covariant Laplacian)

## Build (from this directory)
    rustc -O --edition 2021 --crate-name bismuth --crate-type rlib ../dev/w16/bismuth/src/lib.rs -o bin/libbismuth.rlib
    rustc -O --edition 2021 -C target-cpu=native --extern bismuth=bin/libbismuth.rlib laph.rs -o bin/laph
    rustc -O --edition 2021 -C target-cpu=native check_laph.rs -o bin/check_laph        # std only, no bismuth
    rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib mkconf.rs -o bin/mkconf # test configs
`-C target-cpu=native` is optional: the hot kernels dispatch to AVX2/FMA at run time. Without it the output is byte-identical.

## Run
    taskset -c 16-23 nice -n 10 bin/laph <config> <n> <N_v> <basis out> [threads=8, max 16]
    taskset -c 16-23 nice -n 10 bin/check_laph <config> <n> <N_v> <basis> [threads] [deflated slices]
    bin/check_laph --dense <config> 8 <N_v> <basis> <t>     # dense reference, n = 8
    bin/laph --selftest
    bin/laph --slice <config> <n> <N_v> <t>                 # one slice, verbose iteration log
Outputs are `<basis>` (LE f64, [t][vector][xyz][colour][re,im], xyz = (x n + y) n + z, the same format as basis.rs),
`<basis>.evals` ("t index eigenvalue residual") and `<basis>.guard` (lambda_{N_v-1} and the 10 extra converged
eigenvalues lambda_{N_v} ... lambda_{N_v+9} per slice). Env `LAPH_APE_STEPS` / `LAPH_APE_ALPHA` (default 20 / 0.5)
exist only for tests.

## Algorithm and conventions
* Smearing, thesis eq. 2.46-2.49: U'_k(x) = Proj_SU(3)[U_k(x) + alpha sum_{j!=k} C_kj(x)], with
  C_kj = U_j(x) U_k(x+j) U_j(x+k)^+ + U_j(x-j)^+ U_k(x-j) U_j(x-j+k). There is no (1-alpha) factor, and all links of a step
  are updated at once from the previous step. 20 steps, alpha = 0.5, spatial links of one time slice only.
* Proj_SU(3)(W) = argmax_{X in SU(3)} Re tr(X^+ W), the definition the thesis cites (Liang et al. 1993). It is
  computed in three stages: the polar factor W(W^+W)^{-1/2} by scaled Newton, then removal of the det phase
  (X det(X)^{-1/3}, principal root), then Cabibbo-Marinari SU(2)-subgroup maximisation sweeps (exact 2x2 maximiser)
  until every rotation angle is below 1e-15. Polar plus det removal alone is not the SU(3) maximiser; the
  Cabibbo-Marinari stage makes the result the exact maximiser, which the tests verify (stationarity 1e-15, no
  random SU(3) neighbour does better). Because the projection is invariant under W -> cW for c > 0,
  "U + alpha*staples" and "(1-alpha')U + alpha'*staples" are the same smearing when alpha = alpha'/(1-alpha').
* -Lap v(x) = 6 v(x) - sum_k [U'_k(x) v(x+k) + U'_k(x-k)^+ v(x-k)], periodic in space (thesis eq. 2.61, sign flipped).
* Eigensolver: Chebyshev-filtered block subspace iteration (Zhou-Saad scaled filter), with filter interval [theta_k, 12].
  12 is a rigorous upper bound because the links are unitary. The block has k = 256 columns, starting from fixed
  pseudo-random vectors (seed 0x1A9E5EED0000 + t). Degrees are optimised per column (ChASE style, 6..40, 16 in the
  first iteration). Each iteration runs CGS2 against the locked vectors, CholQR2 and Rayleigh-Ritz. The dense
  Hermitian eigensolver is Householder plus QL. Columns lock once ||r|| < 1e-11. The iteration stops when
  N_v + 10 pairs have locked and no unlocked Ritz value lies below lambda_{N_v-1}. If an exact degeneracy straddles
  the block edge, the block grows (free field). Finally the vectors are re-orthonormalised if needed, each
  vector's largest-magnitude component is made real and positive, and the Rayleigh quotients and residuals are
  recomputed. Each slice runs single-threaded and the threads share out the time slices, so the output is
  byte-identical across reruns and thread counts.
* The thesis used thick-restart Lanczos with a degree-8 Chebyshev filter on [4, 15] and residual 1e-8. The method
  here is different but meets a stricter target: residual <= 1e-11, orthonormality ~1e-15.

## Verification (all measured on this host)
Test logs are in `selftest.log`, `run-*.log`, `check-*.log` and `test/`.
* `laph --selftest`, 32 checks, all PASS:
  - The consumer site formula (projection.cu / bridge.rs) equals bismuth's Lattice even-odd index for every site at n = 8, 16, 24.
  - The neighbour tables match GaugeField::step and the extracted links match GaugeField::link.
  - Eigenvectors embedded in 4D with the consumer formula satisfy the 4D spatial Laplacian built from
    GaugeField::step/link to a residual of 1.2e-12.
  - SU(3) projection: unitary with det 1 to 6e-15, stationary to 4e-15, no random neighbour improves it,
    Proj(X) = X, and Proj(3.7 W) = Proj(W).
  - APE smearing: alpha = 0 gives the identity to 1e-15, smeared links are unitary to 1.5e-15, and smearing is
    gauge covariant to 2.4e-15.
  - Free field at 8^3 matches the analytic spectrum to 1e-14, and the smeared spectrum is gauge invariant to 2.4e-14.
* 8^3 (16x8^3 thermalised test field `test/th8`):
  - The dense 1536x1536 reference in check_laph (Householder plus Sturm bisection) agrees to <= 2.3e-14 on t = 0, 5, 11, 15.
    The Sturm count below (lam199+lam200)/2 is exactly 200 on each of those slices.
  - Unsmeared run vs the kit's Eigen `ablation/modes.cpp`, which has its own openQCD reader and uses the QUDA site
    map: eigenvalues agree to 1e-15 and the 8 lowest vectors have |overlap| = 1 - 1e-15 at t = 8 and 15. A control
    with x and z swapped gives an overlap of 0.53.
  - Under a random gauge transformation the eigenvalues change by at most 3.2e-14 (all 16 x 200). For the unit field
    the eigenvalues match 4 sum sin^2(pi k/L) x 3 colours to 1.5e-14, including the 72-fold shell that straddles index 200.
* 16^3 (`dev/w16/0x527621`): 32 slices in 52 s. Gauge invariance holds to 1.9e-14. check_laph: residual 1.0e-11,
  orthonormality 1.5e-14, deflated gap +1.7e-3.
* 24^3 (`gpu276/fields/0x526601`, 48x24^3): **468 s wall on 8 E-cores (taskset 16-23, nice 10), RSS 3.3 GB**.
  Eigenvalues span 0.01151-0.41180, the max residual is 9.98e-12 and the max orthonormality error 3.1e-15.
  check_laph agrees on residuals (1.0e-11) and on |lambda - evals| (1.4e-14), the eigenvalues are ordered, and its own
  orthonormality measure is 2.1e-14. It ran the deflated re-search on 16 slices: every lowest eigenvalue of
  P(-Lap)P lies above lambda_199 (min gap +3.5e-4) and converges from above onto the generator's lambda_200.
