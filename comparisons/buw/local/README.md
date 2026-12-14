# Local pilot validation, 14 December 2026

No BUW allocation, Slurm launch or original Em1 inputs were used here. Both series ran
on the same shared EPYC 9V74 VM with logical CPU affinity only. The first exercised the
small default fixtures with three vendors before adding snapshots of supplied inputs.
The second ran from a fresh extraction of the final pilot archive and exercised the
supplied-file path using known **synthetic** fixtures on four CPUs.

- [Small inputs](smoke-summary.csv), [raw](smoke-raw.csv), [builds](smoke-run.json).
  120 processes, 480 calls. Both Bismuth revisions missed three strict checks per
  small batch. No vendor passed the full batch. All candidate outputs matched previous.
- [Supplied synthetic files](supplied-summary.csv), [raw](supplied-raw.csv),
  [builds](supplied-run.json). 32 processes, 128 calls. Projection seed 624179, first
  four solution columns. 8.095 vs 43.265 ms previous and 8.099 ms oneMKL, effectively
  tied with MKL in this sample. Single table seed 607321, all 441 entries. Candidate
  466.5 vs previous 444.8 and OpenBLAS 837.9 ms. MKL had five strict misses. Keep
  the earlier repeated controls and the 800 batch failures in scope.
- Also rejected missing allocation, excess CPUs, wrong file size and incomplete trials.
  Recomputed the smoke summary exactly. Run python3 -B comparisons/buw/test_review.py
  for five checks of the summary logic. Return archives contain only the three
  indicated files, without matrices. Check current cluster policies before any run.

From a full checkout with both library revisions available, run
`python3 comparisons/buw/package.py Bismuth-BUW-pilot.zip`.
Pilot archive SHA-256 `9706b6719e95681f6d7bfed51f41ca8329ea47140d21e66ad37733f63f5edb50`.
The supplied inputs here were the first 204 columns of the original projection file
and the 800 profile generated with comparisons/meson/input.py.
