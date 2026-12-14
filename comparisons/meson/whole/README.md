# Checking complete synthetic tables, 14 December 2026

**No replay of the report.** GitHub could not resolve 4c86b70, e7d156f or 2934ee7.
The current draft has repair_diagonal, not the reported verify_cancelled. The former
rechecks diagonal pairs and can prove the imaginary part zero under exact adjoint
conditions. The independently solved reverse field in a single report table need
not satisfy those exact identities. Neither its operator data nor its reconstruction
is present. A small nonzero component must never be treated as an exact symmetry.

## Matched timings

[Raw calls](raw.csv), [build hashes](binaries.sha256). AMD EPYC 9V74, CPUs 1–4,
fresh process per engine and pass, four passes in reversed pairs with a rotation.
Median warm wall ms, one cold and one warm invocation per process. Table creation
includes all projections and corrections, excludes input loading and file writes.
Warm calls reuse scratch. Single-thread reference generation on separate CPUs
overlapped some runs. No temperature or throttle counters on this VM.
Tested production 08a01c12170148bcbc3406f2dc625fd22306b61d vs proof c8affa09,
unchanged at PR 1fd54773. The new narrow kernel does not handle these table products.
All candidate outputs matched proof bit for bit. No claim of faster table code.

| Input | Candidate | Proof | OpenBLAS | oneMKL | Strict misses, candidate / OB / MKL |
|---|---:|---:|---:|---:|---|
| 800 profile, holdout 607321 | 407.6 | 417.4 | 889.7 | 975.2 | 0 / 0 / 5 |
| 800, six tables sharing source bank | 2352.5 | 2323.8 | 4744.1 | 5463.0 | 2 / 2 / 22 |
| 1300 unrelated random, 93771 | 1664.8 | 1614.7 | 3039.1 | 3584.4 | 0 / 0 / 0 |

OpenBLAS was the fastest passing external adapter on the holdout and 1300. No tested
engine passed the whole batch. These comparisons use the existing three-column
vendor schedule. Alternative schedules remain open. The 1300 control split 2/4 vs
proof with a 3.1% slower median. Keep monitoring on the original machine.
Peak KiB in candidate / OpenBLAS / MKL order were 380956 / 337408 / 349476,
832016 / 788508 / 800592 and 781860 / 879532 / 893136. Bismuth retained
287827792 bytes vs 245760000 at 800 and 543714128 vs 648960000 at 1300.

## Independent accuracy checks

[All profile checks](profile-errors.csv) use complex extended precision on all 441
entries per table. Count relative errors above 1e-12 without an absolute floor.
Indices are zero based. Earlier seed 378751 still misses at 14, seed 451283 passes.
The new single holdout peaks at 3.40e-13 or less. The batch fails at (table 0, entry 376)
and (table 4, entry 288). Comparing only disagreements between two ordinary builds
missed the latter. They can agree while both are inaccurate.

[Random control](random-errors.csv) uses three base-2^18 digits of each dyadic
sample, exact small integer products using NumPy matrix multiplication and extended
precision recombination and trace. With k at most 1024, even three same-degree layers
have real and imaginary absolute sums bounded by 6 × 1024 × 2^36, below 2^53.
The script checks representability and only accepts this generator. Cross-checked
all 441 entries on a random 138 control, seed 928376, against direct long-double
multiplication within 1e-14 relative. This is a separate numerical reference,
not a new timed competitor. Candidate maximum relative error at 1300 was 2.06e-14.

## Compensation experiment only

A separate bench_openblas adapter repeats one indicated entry from both original
operands after computing the table. [Separating real and imaginary lanes](lanes.csv)
was slower at every tested seed. Reject it. [Keeping adjacent pairs](interleaved.csv)
reduced additional warm time in 12/12 paired processes vs the original diagnostic
(tag serial, also four threads). Both versions returned identical files.

| Seed, entry | Original extra ms | Interleaved extra ms | Before relative | After relative |
|---|---:|---:|---:|---:|
| 378751, 14 | 279.2 | 200.8 | 1.98e-12 | 2.70e-13 |
| 751388, 376 | 490.1 | 379.4 | 3.70e-12 | 2.21e-13 |
| 751392, 288 | 537.1 | 465.4 | 1.68e-12 | 8.85e-14 |

Do not enable this automatically. It selects known misses, assumes moderate scales
and may return a small imaginary residue where production proved exact zero.
The two extra projections also consume memory outside reported scratch. A safe
production design must retain exact corrections, prove range safety and find
suspects before seeing the answer. Test a chunk-based error estimate and reuse
of corrected panels on new asymmetric data.

## Reproduce

Use the [previous adapter setup](../README.md#reproduction) including proof, ob,
mkl and their batch binaries, Rust 1.100.1, NumPy 2.3.5, LP64 oneMKL 2026.2.2 GNU
and OpenBLAS 0.3.29 pthread. Use the [new rlib](../../projection/narrow/README.md#reproduce).
Run from the root with CPU affinity and the indicated libraries in the search path.
Reference generation needs only one thread per process.

```bash
m=comparisons/meson
flags=(--edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6)
mkdir -p "$out"/{candidate,batch/candidate,serial,lanes,interleaved,refs}
rustc "${flags[@]}" --extern bismuth="$out/libcandidate.rlib" "$m/bench_openblas.rs" -o "$out/candidate/bench_openblas"
rustc "${flags[@]}" --extern bismuth="$out/libcandidate.rlib" --cfg batch "$m/bench_openblas.rs" -o "$out/batch/candidate/bench_openblas"
python3 -B "$m/recheck.py" "$out" whole-runs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B "$m/full_reference.py" "$out/refs" 378751/378751 451283/451283 607321/607321 75139{0..3}/751388 75138{8,9}/751388
python3 -B "$m/full_reference.py" "$out/refs" check "$out"/final/profile-800-{378751,451283}-4 "$out"/whole-runs/{profile-800-607321,batch-800-751388}-4
python3 -B "$m/random_reference.py" "$out/whole-runs/random-1300-93771-4"
for tag in serial lanes interleaved; do
  extra=()
  if [[ $tag != serial ]]; then extra=(--cfg "$tag"); fi
  rustc "${flags[@]}" -C target-feature=+avx2,+fma --extern bismuth="$out/libproof.rlib" \
    "${extra[@]}" "$m/compensated.rs" -o "$out/$tag/bench_openblas"
done
for tag in lanes interleaved; do
  python3 -B "$m/reproject.py" "$out" "$out/refs" "$tag"
done
```
