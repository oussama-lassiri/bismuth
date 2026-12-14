# Connected meson tables · 14 December 2026

This is a synthetic Stage 3 experiment on the open draft. [Knechtli et al.](https://arxiv.org/pdf/2603.20178)
describe 200 modes, seven Gaussian profiles and three operator families. The [published article](https://doi.org/10.1103/rs22-dx23)
says the data are available on request. No request was sent. The separate local report uses generated gauge
data, a different executable and commits 4c86b70, e7d156f and 2934ee7 which could not be resolved in the connected repo.
Its 24-core i9, RTX 5080, 441-component correction and original inputs remain untested here.
The accessible earlier PR corrects only diagonal pairs (49 in this bank).

## What changed

- Split independent corrections across the existing pool, respecting the calling thread limit.
- Decompose exact signed products into overlapping 32-bit bins with periodic carries. Walk columns without integer division per element.
  [Rational tests](check_dot.py) exercise cancellation, division, underflow and overflow. The bins add about 2 KiB of stack per active worker.
- For G equal to identity or opposite signs on the two halves, verify R = G F† G, A† = G A G and B† = G B G for the full input.
  Then Tr(A F B R) = Tr((G A)(F B G F†)). Both factors are Hermitian. Conjugation reverses their order and the cyclic trace restores it.
  The imaginary part is exactly zero in mathematics. Check every element with no tolerance and preserve nonfinite outputs.
  One-bit violations and a genuine imaginary signal of 2⁻⁹⁰ have regression tests. Independently solved reverse propagators may fail this check.

## Evidence

[Warm medians in ms](scores.csv), [all samples](raw.csv), [errors](errors.csv), [extended precision](reference.csv).
[Six-table scores](batch-scores.csv), [samples](batch-raw.csv), [errors](batch-errors.csv), [disputed entries](batch-ref.csv).
[Earlier variants](ablation-scores.csv) have separate ablation CSVs. Scores use median of per-process warm medians.
A batch time covers all six calls reusing one scratch vector. Inputs and outputs are allocated before timing. Iteration zero
includes initial workspace and runtime setup. Inputs are regenerated offline. Peak KiB includes all inputs and worker memory.
The vendor adapter streams three source columns. Measure tuned alternative schedules before ranking libraries.

- Synthetic profiles use sorted random eigenvalue surrogates, seven geometric widths, Hermitian blocks and a signed adjoint.
  Six consecutive seeds share the first source bank. Near perturbs the signed adjoint, exact uses binary-scaled weights,
  random uses unrelated matrices. Neither near nor exact enforces symmetry of dense blocks.
- The candidate matches all baseline real components bitwise. Profile and batch imaginary components are zero.
  Both parts must match the baseline bitwise on the other fixtures. The 1e-12 relative check has no absolute floor.
  The two vendor builds disagree on some small entries. Disagreement alone does not establish which answer is correct.
- Extended precision checks all 441 entries on five small fixtures and selected entries on larger tables. For profile seed
  451283, worst relative error across 11 checks fell from 2.83e-12 to 6.08e-13. Seed 378751 still misses at 1.98e-12.
  Retain every miss even if an absolute floor would hide it. Unchecked entries remain open.
- Profile seed 451283 used 287,827,792 bytes of retained scratch against 245,760,000 in each vendor adapter.
  Small random side 46 looked slower in two short trials. Eight fresh processes with 15 warm iterations did not reproduce
  a consistent regression. Random side 800 was effectively unchanged. Shared CPU load varied. Some builds and correctness
  checks ran on other CPUs. The independent runtimes never raced one another. Repeat on a quiet target before acceptance.
- [Early trials](trials.csv) use side 800, seeds 72 (near) and 91215 (profile). A diagnostic base run on near spent
  808.677 of 1198.927 warm ms folding and correcting. A first bin experiment without a zero skip (fast) and
  16-column strips plus the zero skip (tile) gave 1903–2019 and 3264–3415 ms respectively at one thread.
  Reject that combination. The selected implementation preserves column order. No hardware gate or merge approval here.

## Random side 1300 control

In the [first two passes](large-scores.csv) the candidate lost twice to the prior PR, 2005 vs 1793 ms warm.
A [fresh four-pass repeat](repeat-scores.csv) split the wins two each, 1900 vs 1917 ms. Keep this unresolved.
Both builds produced identical results in every pass. The largest relative discrepancy from OpenBLAS was 7.27e-14
or less. Retained scratch was 543,714,128 bytes in both PR builds, 1,138,594,128 in interim and
648,960,000 in each vendor adapter. Raw times and errors use the large- and repeat- prefixes.

## Reproduction

AMD EPYC 9V74 x86-64 VM, Rust 1.100.1 (20ddd0171, LLVM 23.1.5), NumPy 2.3.5. [SHA-256](binaries.sha256).
LP64 oneMKL 2026.2.2 GNU and Debian OpenBLAS pthread 0.3.29+ds-3. Set MKL_DIR and OPENBLAS_LIB_DIR with
linkable libmkl_rt.so and libopenblas.so and include those directories on LD_LIBRARY_PATH. Each runtime gets a
separate executable. Use only a permitted CPU subset. The runner assumes CPUs 1–4 are available.

| Tag | Library revision |
|---|---|
| base | d5eb150ac084421b2de85691bac447473b285e1b |
| par | dc03c00e48ccb8dc95a998c1af504c7a55d511e6 |
| fold | 7bbba7c5681c45188f10ba390497056971e41f7e |
| proof | c8affa09f0931c59bbf283390f4b3eb8439d6b02 (test added in fe5088a) |
| interim | 0267ec7253af29c5de9ad895e48594595a38cc8a, standard API, older accuracy behavior |

Run from the root with a source snapshot for each tag under $src. Build scripts use rustc -O, one codegen unit,
64-byte function alignment, no native CPU flags or LTO. The final batch adapter also needs the proof build.

```bash
m=comparisons/meson
out=$(mktemp -d)
for tag in base par fold proof interim ob mkl; do bash "$m/build.sh" "$tag" "$src/$tag" "$out"; done
bash "$m/batch.sh" "$out"
python3 "$m/check_dot.py"
python3 -B "$m/run.py" "$out" final base,proof,interim,mkl,ob \
  profile/800/451283/4/4/1 profile/800/378751/4/4/1 profile/268/16625/1/4/2 near/516/12291/4/4/2 \
  random/46/47912/4/8/15 random/800/85181/4/4/1 profile/36/3451/4/2/1 near/38/6128/4/2/1 \
  exact/42/55584/4/2/1 random/46/73912/4/2/1
python3 -B "$m/run.py" "$out/batch" final base,proof,interim,mkl,ob batch/800/751388/4/2/1
python3 -B "$m/run.py" "$out" large base,proof,interim,mkl,ob random/1300/93771/4/2/1
python3 -B "$m/run.py" "$out" large-extra proof,base random/1300/93771/4/4/2
python3 "$m/scores.py" "$out/final/raw.csv"
python3 -I "$m/verify.py"  # check all saved trial groups, order, errors and scores
python3 -B "$m/reference.py" "$out/final/profile-800-451283-4"
python3 -B "$m/batch_reference.py" "$out/batch/final/batch-800-751388-4"
```

## Precision experiment

On the first batch table, entry 376 has relative error 3.70e-12 against the extended-precision reference.
Recomputing just the real dot in extended precision on the two stored compact projections (blocks 12 and 24)
still gave 3.23e-12. The projection arithmetic matters. [Compensating both projections and the dot](compensated.rs)
reduced the three [selected relative errors](compensated.csv) below 2.7e-13 but cost another 272–605 ms
per entry warm. Reject automatic use. This is a diagnostic on moderate-scale inputs. It does not choose which
entries need correction, control overflow or provide a general precision guarantee. Peak memory includes two
temporary projections outside the reported caller scratch. A fast error estimate, reuse across affected pairs,
and an independent holdout are still needed.

```bash
mkdir -p "$out/comp"
rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 -C target-feature=+avx2,+fma \
  --extern bismuth="$out/libproof.rlib" "$m/compensated.rs" -o "$out/comp/bench_openblas"
python3 "$m/input.py" "$out/profile" 800 751388 profile
taskset -c 1-4 "$out/comp/bench_openblas" 800 1 "$out/corrected" "$out/profile" 376
```
