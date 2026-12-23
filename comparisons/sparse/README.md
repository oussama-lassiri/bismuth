# Sparse solves against AMGCL and Intel oneMKL PARDISO

One call of `Csr::solve` with default settings, against four AMGCL configurations and the direct solver PARDISO, on twelve matrices from the [SuiteSparse collection](https://sparse.tamu.edu/).

Seconds for one right-hand side from the assembled matrix to the solution, setup included, with the number of steps in brackets. Lower is better. AMGCL shows its fastest configuration for that matrix.

| Matrix | Problem | Unknowns | Bismuth | AMGCL | PARDISO |
|---|---|---:|---:|---:|---:|
| ecology2 | landscape grid | 999,999 | 0.23 (44) | 0.24 (18), aggregation+spai0 | 0.75 |
| parabolic_fem | diffusion, finite elements | 525,825 | 0.15 (55) | 0.18 (31), aggregation+spai0 | 0.75 |
| tmt_sym | electromagnetics | 726,713 | 0.52 (62) | 0.43 (21), aggregation+spai0 | 0.91 |
| tmt_unsym | electromagnetics, nonsymmetric | 917,825 | 0.58 (42) | 0.74 (15), aggregation+spai0 | 1.09 |
| atmosmodd | atmosphere, nonsymmetric | 1,270,432 | 0.49 (59) | 0.43 (8), aggregation+spai0 | 78.85 |
| atmosmodj | atmosphere, nonsymmetric | 1,270,432 | 0.48 (60) | 0.44 (8), aggregation+spai0 | 72.52 |
| G2_circuit | circuit | 150,102 | 0.066 (54) | 0.10 (19), ruge-stuben+spai0 | 0.12 |
| G3_circuit | circuit | 1,585,478 | 0.59 (56) | 0.86 (29), aggregation+spai0 | 1.83 |
| apache2 | 3D structure | 715,176 | 0.35 (60) | 0.49 (16), ruge-stuben+spai0 | 1.64 |
| thermal2 | heat, finite elements | 1,228,045 | 0.70 (56) | 0.97 (18), aggregation+chebyshev | 1.58 |
| FEM_3D_thermal2 | heat, nonsymmetric | 147,900 | 0.053 (37) | 0.81 (3), aggregation+ilu0 | 0.52 |
| af_shell7 | sheet metal, shell elements | 504,855 | 13.56 (4039) | not solved in 1000 steps | 1.01 |

Bismuth is fastest on 8 of the 12, on two of them (`ecology2` and `parabolic_fem`) by less than the 20% that can be noise. AMGCL is 10% to 21% faster on `tmt_sym`, `atmosmodd` and `atmosmodj`, also at the edge of the noise.

`af_shell7` is the weak spot. It models thin metal sheets, where a direct solver is far better than any iterative one here: PARDISO needs 1 second, Bismuth 13.6. Bismuth has no sparse direct solver.

## Conditions

- 22 December 2026, Intel i9-14900KF, 8 threads on 8 performance cores, load average 6 to 21 from other work on the host. Single differences below about 20% can be noise.
- Relative residual at most 1e-10 for Bismuth and AMGCL, measured on the returned numbers. PARDISO goes further, to between 1e-13 and 1e-16.
- Best of up to five runs, three for PARDISO. A program was stopped after 60 seconds per matrix (PARDISO: 150), so some slow AMGCL configurations have no line in [the log](results-20261222.txt).
- AMGCL [f741c2c](https://github.com/ddemidov/amgcl/tree/f741c2c8c7f547c255a75daffd9d7372ccf9a061) with a single-precision preconditioner inside a double-precision iteration, default parameters, at most 1000 steps. PARDISO from oneMKL 2025.3 with parallel reordering. Neither was tuned per matrix, and neither was Bismuth.
- PARDISO can reuse its factors, so it gains ground with many right-hand sides that arrive one after another.

## Which matrices were unseen

`atmosmodd`, `FEM_3D_thermal2`, `thermal2` and `G3_circuit` were used while the solver was developed. The other eight were first run after it was finished. In that first run `apache2` took 3.6 seconds and 4420 steps, which exposed a mistake: rows with only weak couplings were left out of the coarse grids. The table shows the solver after the fix.

## Run it again

You need Rust, g++, an AMGCL checkout and `libmkl_rt.so.2`. Download the matrices in MatrixMarket format into one folder.

```sh
comparisons/sparse/build.sh path/to/amgcl out
out/bismuth convert matrices/*.mtx
export BISMUTH_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_THREADING_LAYER=GNU BISMUTH_MKL_LIB=path/to/libmkl_rt.so.2
taskset -c 0,2,4,6,8,10,12,14 out/bismuth matrices/*.mtx
taskset -c 0,2,4,6,8,10,12,14 out/amgcl matrices/*.csr
taskset -c 0,2,4,6,8,10,12,14 out/pardiso matrices/*.csr
```
