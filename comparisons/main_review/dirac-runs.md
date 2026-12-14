# Raw four-source Dirac measurements

## Order 0 main

```text
RESULT what=gauge file=/workspace/scratch/0d241c477862/verify/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=4986 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=15243.8 hwm_mib=1981.4
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=64943.8 ms_per_rhs=16235.95 iters=52 restarts=3 solver_res=1.729e-11 independent_res=1.729e-11
RESULT hwm_mib=6489.5
```

## Order 0 combined drafts

```text
RESULT what=gauge file=/workspace/scratch/0d241c477862/verify/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=3575 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=15047.5 hwm_mib=1981.2
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=78833.9 ms_per_rhs=19708.49 iters=52 restarts=3 solver_res=1.509e-11 independent_res=1.509e-11
RESULT hwm_mib=6003.7
```

## Order 0 openQCD

```text

Computation of quark propagators
--------------------------------

Program version openQCD-2.4.3
The machine is little endian
48x24x24x24 lattice, 12x24x24x24 local lattice, 12x24x24x24 thread-local lattice
4x1x1x1 MPI process grid, 1x1x1x1 process block size
1 OpenMP thread

Random number generator:
level = 0, seed = 73099

Dirac operator:
kappa = 0.1204819277108434
mu = 0.0
isw = 0, csw = 1.769

Open boundary conditions
cF = 1.0
theta = 0.0,0.0,0.0

Source fields:
x0 = 16
nsrc = 4

Solver 0:
SAP_GCR solver
nkv = 16
isolv = 1
nmr = 4
ncy = 5
nmx = 256
istop = 0
res = 1.0e-10

SAP block size:
bs = 4 4 4 4

Input configuration storage type = exported

Output configuration storage types = exported

Configurations no 1 -> 1 in steps of 1

Configuration no 1
Configuration Em1Opn_n1 read from disk in 2.04e+00 sec
Computation of propagator completed
status = 4
Dirac equation solved in 1.35e+01 sec per source field (average 1.35e+01 sec)
Solution saved in 2.21e+00 sec (average 2.21e+00 sec)
Configuration no 1 fully processed in 6.26e+01 sec (average = 6.26e+01 sec)
```

## Order 0 openQCD residuals

```text
RESULT what=gauge file=/workspace/scratch/0d241c477862/verify/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=3949 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=16329.6 hwm_mib=1981.1
RESULT openQCD rhs=0 true_rel_res=6.218094070762e-11
RESULT openQCD rhs=1 true_rel_res=5.945233411158e-11
RESULT openQCD rhs=2 true_rel_res=6.149267218814e-11
RESULT openQCD rhs=3 true_rel_res=6.155795676570e-11
```

## Order 1 openQCD

```text

Computation of quark propagators
--------------------------------

Program version openQCD-2.4.3
The machine is little endian
48x24x24x24 lattice, 12x24x24x24 local lattice, 12x24x24x24 thread-local lattice
4x1x1x1 MPI process grid, 1x1x1x1 process block size
1 OpenMP thread

Random number generator:
level = 0, seed = 73099

Dirac operator:
kappa = 0.1204819277108434
mu = 0.0
isw = 0, csw = 1.769

Open boundary conditions
cF = 1.0
theta = 0.0,0.0,0.0

Source fields:
x0 = 16
nsrc = 4

Solver 0:
SAP_GCR solver
nkv = 16
isolv = 1
nmr = 4
ncy = 5
nmx = 256
istop = 0
res = 1.0e-10

SAP block size:
bs = 4 4 4 4

Input configuration storage type = exported

Output configuration storage types = exported

Configurations no 1 -> 1 in steps of 1

Configuration no 1
Configuration Em1Opn_n1 read from disk in 3.19e+00 sec
Computation of propagator completed
status = 4
Dirac equation solved in 1.15e+01 sec per source field (average 1.15e+01 sec)
Solution saved in 1.13e+00 sec (average 1.13e+00 sec)
Configuration no 1 fully processed in 5.04e+01 sec (average = 5.04e+01 sec)
```

## Order 1 openQCD residuals

```text
RESULT what=gauge file=/workspace/scratch/0d241c477862/verify/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=3606 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=14544.6 hwm_mib=1981.1
RESULT openQCD rhs=0 true_rel_res=6.218094070762e-11
RESULT openQCD rhs=1 true_rel_res=5.945233411158e-11
RESULT openQCD rhs=2 true_rel_res=6.149267218814e-11
RESULT openQCD rhs=3 true_rel_res=6.155795676570e-11
```

## Order 1 combined drafts

```text
RESULT what=gauge file=/workspace/scratch/0d241c477862/verify/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=3356 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=14072.3 hwm_mib=1981.4
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=74947.1 ms_per_rhs=18736.78 iters=52 restarts=3 solver_res=1.630e-11 independent_res=1.630e-11
RESULT hwm_mib=6003.5
```

## Order 1 main

```text
RESULT what=gauge file=/workspace/scratch/0d241c477862/verify/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=3449 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=14157.7 hwm_mib=1981.3
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=85904.7 ms_per_rhs=21476.17 iters=52 restarts=3 solver_res=1.745e-11 independent_res=1.745e-11
RESULT hwm_mib=6489.5
```

## OpenQCD input card

```text
[Run name]
name         Em1Opn_

[Log directory]
log_dir      /workspace/scratch/bffbe9bee78b/audit-physics/results/0.openqcd-stdin/log

[Configurations]
type         e
cnfg_dir     /workspace/scratch/0d241c477862/verify/cnfg
block_dir    /workspace/scratch/0d241c477862/verify/cnfg
local_dir    /workspace/scratch/0d241c477862/verify/cnfg
nio_nodes    1
nio_streams  1
first        1
last         1
step         1

[Propagators]
types        e
cnfg_dir     /workspace/scratch/bffbe9bee78b/audit-physics/results/0.openqcd-stdin/prop
block_dir    /workspace/scratch/bffbe9bee78b/audit-physics/results/0.openqcd-stdin/prop
local_dir    /workspace/scratch/bffbe9bee78b/audit-physics/results/0.openqcd-stdin/prop
bs           8 12 12 24
nio_nodes    1
nio_streams  1

[Random number generator]
level        0
seed         73099

[Dirac operator]
kappa        0.12048192771084337
mu           0.0
isw          0
csw          1.769

[Boundary conditions]
type         0
cG           1.0
cF           1.0
theta        0.0 0.0 0.0

[Source fields]
x0           16
nsrc         4

[Solver 0]
solver       SAP_GCR
nkv          16
isolv        1
nmr          4
ncy          5
nmx          256
istop        0
res          1.0e-10

[SAP]
bs           4 4 4 4
```
