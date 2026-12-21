# enginelab: three solvers on one A100 (research, unscored)

Two candidates to replace the raced solver (Duet2) were built on 20 December 2026, both measured only on an RTX 5080:

- **Comet** (parallel thread): stores the solver's working vectors in 8 bits instead of 16 and tracks the
  remaining error in 32-bit arithmetic between the mandatory 64-bit checks. With it comes **Spectrum**, a
  projection that replaces the FP64 matrix product by a packed INT8 one. Source in `comet/`, unchanged.
- **Duet3** (this thread): the same solver step with about a third of the floating-point instructions. Source
  in `duet3/`.

The RTX 5080 is limited by memory traffic and by slow 64-bit arithmetic. The A100 is not: in the GPU278 pilot
the projection took 26 ms of a 325 ms Em1-like tile on the A100 against 279 ms of 766 ms on the RTX. So the local
figures do not carry over, and this job measures all three solvers on the A100 in the race's own test program.

- Stage 1 (about 3 minutes): one solver step alone on a synthetic 48 x 24^3 field. Rows: `base` (Duet2 as raced),
  `lean` (the Duet3 step), `self` and `lean-self` (same arithmetic, no scattered reads), `copy` (memory traffic
  only). The `comet` rows are Comet's 8-bit step.
- Stage 2 (about 20 minutes): complete solves on the race kit's tuning inputs for Em1-like, Light and Charm.
  Four runs per case, each its own process: `duet2` (the library built in the race folder), `comet` (race FP64
  projection), `duet3`, `comet+spectrum`. Each run is 12 tiles of 16 inputs through the race kit's slice program,
  which checks every answer and one projection entry per input on the CPU and stops the run on a failed check.
  Three profile runs per case follow and print where the solver time goes. Held-out fields are not used.

The job reads a built GPU278 folder (the finished pilot if it is still there, else the final race) and writes only
into its own folder. `submit.sh` queues it behind every race job that is still queued or running and refuses to
submit when no such folder exists.

## Reading the result

- Check first: Stage 1 `base` should be near 1.76 ms per K and Stage 2 `duet2` near 299 / 605 / 118 ms solver time
  per tile (Em1-like / Light / Charm), the pilot's numbers. If not, the run is not comparable.
- `STAGE2 RESULT <case> solver alone` and `whole tile`: how many times faster than Duet2 each candidate is on the
  A100. `clean` means every tile passed the CPU check and nothing fell back (Duet3 falls back to Duet2; Comet has
  no fallback, a failed tile fails its run).
- `comet+spectrum` can gain at most what the projection costs on the A100: 8% (Em1-like), 4% (Light), 18% (Charm)
  of the tile. If the A100's cuBLAS refuses the INT8 product, that run reports `FAILED ... GEMM 15` and the other
  runs still count.
- Stage 1 tells why: `lean` much faster than `base` means arithmetic limits the A100 step (Duet3's route);
  `comet` much faster than `base` means memory traffic does (Comet's route); both means the two can be combined.

## Files

`hoplab/` step benchmark; `duet3/` lean engine (`lean.cuh`, `solve3.cuh`, `device3.cu`; `duet2.cuh` and `solve2.cuh`
are the raced files, kept as its fallback); `comet/` Comet's `device2.cu`, `duet2.cuh`, `solve2.cuh` and
`spectrum.cu`, byte-for-byte from the parallel thread's package, plus `spectrum_marked.cu`, a three-line wrapper
that prints `PROJECTION spectrum` when that library is the one loaded; `inc/` headers of the GPU278 kit;
`stage2.py`, `run.sh`, `lab.sbatch`, `submit.sh`, `status.sh`, `collect.sh`.

## Local rehearsal (RTX 5080, 16 x 8^3)

Both stages ran twice. With cuBLAS 12.8 all twelve scored runs and nine profile runs were clean. With the host's
older cuBLAS 12.0 the three `comet+spectrum` runs failed with `GEMM 15` as that library does on this card, and all
other runs were clean. Nothing was written into the folder the job read from. Stage 2 at 48 x 24^3 could not be
rehearsed locally with the race's slice program (it needs more than 16 GB with the raced library); the pilot ran
the same program at that size on the A100 in under a minute per run.
