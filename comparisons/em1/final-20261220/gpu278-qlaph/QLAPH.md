# QUDA-LapH (quda_laph develop e74c74b) as a perambulator rival: build, conventions, timing, cluster kit

Everything here lives in this directory: `qlaph/`, abbreviated `Q`, at
`/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277/qlaph`.
"Local" means the workstation `<workstation>`: an NVIDIA GeForce RTX 5080 (16 GB, driver 595.112.07)
with the CUDA 12.0 toolkit, running cores 24-31 under nice 10 behind the shared `gpu.lock`.
Local numbers are a rehearsal only. The GPU is not an A100, the host is shared, and the binaries are
sm_80 code JIT-compiled from PTX for this card.

## 0. Status per task

| # | Task | Status |
|---|------|--------|
| 1 | QUDA c1224c5 build | **Done locally** (sm_80, the requested feature set). On the cluster: **configure rehearsed offline from the package**; the full A100 build is **not yet run**. |
| 2 | quda_laph e74c74b build | **Done locally.** One source patch (C++17 → C++20) plus include flags on the command line. A second variant with the optional half-sloppy patch also builds. |
| 3 | End-to-end runs and formats | **32×16³ done and validated** against our own perambulator table: max relative column error **5.3e-12** (MG). **48×24³, N_v=200, one source time, done for 4-8 of the 200 vectors** (16-32 RHS), because a 16 GB card fits only ~4 RHS per MG batch. Converter, reader and basis transform are done and tested. |
| 4 | Timers and local roster | **Done on 32×16³**: BiCGStab (double, single, plus half via the patch), GCR (single, half), MG with and without deflation, batches 8/16/32. **GCR at batch 32 fails locally**, a local-build issue (§7). 48×24³ spot numbers for MG and BiCGStab. |
| 5 | PLEIADES SLURM kit | **Done and rehearsed**: package checksum, build.sbatch dry run, offline QUDA configure, run.sbatch dry run, and a **real local run.sbatch execution** (w16, two roster entries, reference match 5.3e-12). Not yet run on PLEIADES. |

## 1. Builds

### 1.1 QUDA (`build-quda-local.sh`, log `logs/build-quda-local.log`, about 27 min on 8 cores)

Source: `src/quda`, a clone of `c1224c5881a3cd947952de7ebf817319b9a6af61`. Dependencies vendored offline:
- CCCL `263dd82` (`src/cccl`);
- Eigen (`src/eigen.tar.bz2`);
- CPM 0.40.2.

CMake 3.31.6 and ninja come from a uv venv (`tools/venv`, no sudo). Compiler is gcc-12 (CUDA 12.0 rejects gcc-13). Configure options:

```
QUDA_TARGET_TYPE=CUDA QUDA_GPU_ARCH=sm_80 QUDA_MPI=ON QUDA_QMP=OFF QUDA_OPENMP=ON QUDA_ENABLE_MMA=ON
QUDA_DIRAC_DEFAULT_OFF=ON QUDA_DIRAC_WILSON=ON QUDA_DIRAC_CLOVER=ON QUDA_DIRAC_LAPLACE=ON
QUDA_CLOVER_DYNAMIC=ON QUDA_CLOVER_RECONSTRUCT=ON QUDA_MULTIGRID=ON
QUDA_INTERFACE_QDP=ON QUDA_INTERFACE_OPENQCD=ON QUDA_INTERFACE_MILC=OFF
QUDA_PRECISION=14 QUDA_RECONSTRUCT=7 QUDA_MULTIGRID_NVEC_LIST=6,24,32
QUDA_MAX_MULTI_RHS=16 QUDA_MULTIGRID_MRHS_LIST=16 QUDA_MAX_MULTI_BLAS_N=9   (local)
QUDA_MAX_MULTI_RHS=32 QUDA_MULTIGRID_MRHS_LIST=16,32                         (cluster)
shared libs, no tests, QUDA_BACKWARDS=OFF, QIO/USQCD downloads OFF
```

- **SERIAL vs PARALLEL: PARALLEL everywhere.** QUDA is built with MPI and quda_laph with `-DARCH=PARALLEL`, run as `mpirun -n 1 … -npartitions 1 1 1 1`. quda_laph's PARALLEL build uses MPI-IO for the perambulator and eigenvector files. A SERIAL build would need QUDA without MPI, which is a second QUDA build for no benefit on one GPU.
- **MAX_MULTI_RHS:** local CUDA 12.0 has no large-kernel-argument support (`QUDA_LARGE_KERNEL_ARG=OFF`), so QUDA caps `MAX_MULTI_RHS` at 16. Larger batches are split internally; see §7 for the GCR consequence. On the cluster (CUDA 12.9.1) large kernel args are ON and the kit uses `MAX_MULTI_RHS=32`, `MRHS_LIST=16,32`. The offline configure rehearsal from the package accepted those values.
- **MPI:** the system MPICH (`~/.local/opt/mpich`) was built `--disable-romio`, so it has no `MPI_File_*`. I built a private MPICH 4.2.3 *with* ROMIO (`build/mpich`; same configure apart from ROMIO, same soname `libmpi.so.12`). quda_laph compiles with it, and QUDA picks it up at run time through `LD_LIBRARY_PATH` (`env-local.sh`). On the cluster, OpenMPI 5.0.8 has ROMIO/OMPIO, so no special handling is needed.

### 1.2 quda_laph (`build-qlaph-local.sh`, log `logs/build-qlaph-local.log`)

Source: `src/quda_laph` at `e74c74b776126237c37c7fe70879b0552ea61114`. The build copies the tree, applies `patches/*.patch` and runs CMake with
`-DARCH=PARALLEL -DQUDA_DIR=… -DHOSTCBLAS=OPENBLAS` (OpenBLAS 0.3.34 locally, 0.3.28 built on the cluster).

- **Source patches (`patches/`, complete list):** `0001-cxx20.patch` sets `CMAKE_CXX_STANDARD` 17 → 20 in `source/CMakeLists.txt`. QUDA c1224c5's installed headers need C++20.
- **Build-flag workaround, no source change:** quda_laph links the plain `quda` target, not `QUDA::quda`, so it does not inherit QUDA's `include/targets/{cuda,generic}` directories (`dbldbl.h` not found). Fix: `CMAKE_CXX_FLAGS="-O3 -fopenmp -I$QUDA/include/targets/cuda -I$QUDA/include/targets/generic"`.
- **Optional, not as shipped:** `patches-optional/0101-half-sloppy-NOT-UPSTREAM.patch` (2 functional lines in `quda_info.cc`) lets `<CUDASloppyPrecision>half</CUDASloppyPrecision>` select `QUDA_HALF_PRECISION`. Build it with `VARIANT=half bash build-qlaph-local.sh` → `build/quda_laph-half/`. See §6.4.

## 2. Input XML and physics conventions

`tools/make_input.py` writes every input used here (examples in `inputs/`; the 48³ one is `inputs/w24-mg-b4-ev8.xml`).

- **Task:** `LAPH_QUARK_PERAMBULATORS` with `QuarkPerambulatorInfo` (gauge, stout, LapH, file stub, action, output file list, inverter) and a `ComputationSet` of `<Computation><SourceTime>…` plus optional `SourceLaphEigvecIndexMin/Max`.
  - Batching keys: `NumSinksBeforeProject` = RHS per multi-RHS solve, `NumSinksInProjectBatch` and `NumEigsInProjectBatch` (projection tiling), and `UseMultiSrcInverter yes`.
  - `<ReportGflops/>` prints the inverter GFLOP/s.
- **Gauge:** `<FileFormat>CERN</FileFormat>` reads the openQCD-2.4.3 export format. The CERN reader maps openQCD (x0,x1,x2,x3) → quda_laph (t,x,y,z), the same identification as our kit. The read plaquette matched (0.555204 on w16).
  - The file *name* must match `<EnsembleName>r<MarkovChainNumber>n<ConfigNumber>`, hence the symlinks in `runs/fields/` and `EMr001n1` in the cluster run.
- **Boundary conditions:** `<FermionTimeBC>antiperiodic</FermionTimeBC>` in the gauge info and `<TimeBC>antiperiodic</TimeBC>` in the action must agree.
- **Action:** `WILSON_CLOVER` with `<Kappa>` or `<Mass>`; m0 = 1/(2κ) − 4.
  - `<clovCoeff>` is c_sw itself; QUDA's `clover_coeff = c_sw·κ` is formed internally.
  - quda_laph uses `QUDA_MASS_NORMALIZATION`, i.e. M = 4 + m0 − ½Σ[(1−γμ)U + (1+γμ)U†] + c_sw clover. That is openQCD's D_w, with no 2κ rescaling (rescale factor 1).
  - Em1: κ = 0.13270, c_sw = 1.9095187. Charm check point: m0 = +0.15, c_sw = 1.769.
- **Tolerance:** `<Tolerance>1.0e-10</Tolerance>` is the relative L2 residual of the even-odd preconditioned system (QUDA `QUDA_L2_RELATIVE_RESIDUAL`). quda_laph prints the true residual per RHS ("Residual for src i = …"), and that is what the tables report as `max_res`.
- **Em1 κ converges** on the synthetic 48×24³ field 0x526601: MG 14 outer iterations, BiCGStab 93-95, residual ≤ 9.5e-11. The Charm fallback was therefore not needed at 48³.
- **Solver profiles (`make_input.py --solver`):**

  | Profile | Settings |
  |---|---|
  | `bicgstab` | ReliableDelta 0.01 |
  | `gcr` | NKrylov 16 |
  | `mg` | GCR_MULTIGRID, 2 levels; NKrylov 24; level 0 blocks `4 6 6 6` (48×24³) or `4 4 4 4` (32×16³), null space S = 24 vectors, 500 setup iterations, coarse solve 0.25/50, smoothing 0 pre / 8 post; level 1 0.1/50; RunVerify false |
  | `mg-defl` | as `mg`, plus TRLM deflation of the coarsest level: 128 (48³) or 64 (32³) vectors, tolerance 1e-6, 200 restarts, Chebyshev order 16, cutoff 0.1 |

  The MG settings are modelled on CLS E250/J250 production inputs and adapted to 48×24³. quda_laph *requires* single sloppy precision for MG (`inverter_info.cc:660`) and internally uses half precision for the MG preconditioner and null vectors.

## 3. Eigenvectors

### 3.1 quda_laph's own (SMEAR_GAUGE_FIELD + SMEAR_QUARK_FIELD tasks)

These tasks apply stout smearing (n × ρ) and then a 3D TRLM Lanczos with Chebyshev acceleration. The vectors are written as `<stub>_level.<k>`, `k = 0..Nev−1`. Tested on w16 (Nev 8, 2×0.1 stout, Krylov 32): exit 0 in 47 s, vectors orthonormal per slice to 5e-15. Input: `inputs/w16-eigvecs-nev8.xml`; output: `runs/ev/native16/`.

quda_laph fixes a phase on vectors it computes: site (0,0,0), colour 0 real and positive. Vectors it *reads* are not modified.

> Our basis uses APE smearing, but quda_laph can only stout-smear. A "compute" run therefore gives a *different* LapH subspace from ours and its perambulators are not comparable element-wise. Use `BASIS=<file>` (converter below) for every comparison.

### 3.2 File format (IOMap; reader/writer `tools/qlaph_iomap.py`)

```
byte 0        'L'|'B' endianness
bytes 1..32   file ID, space padded: "Laph--SmearedQuarkLevelFile"
data start = 33; positions below are relative to it
+0  uint64 map start   +8  'Y'|'N' checksums   +9 int32 len + header XML
records: uint64 size + payload;  map: uint64 nrec, uint64 keysize(4), uint32 keys[], uint64 pos[], 'E'
header: <LaphEigenvectors><GluonStoutSmearingInfo>…<GaugeConfigurationInfo>…
        <QuarkLaphSmearingInfo><LaphSigmaCutoff/><NumberLaphEigvecs/></…><Level>k</Level>
record key k: LattField payload = uint32[6] (4, NX, NY, NZ, NT, bytes/site=48) +
        complex<double>[T][Z][Y][X][colour]   (lexicographic x fastest, t slowest)
```

When the vectors are read, `checkHeader` requires the stout `LinkIterations`/`LinkStapleWeight`, `LaphSigmaCutoff` and `NumberLaphEigvecs` to equal the task XML exactly. The gauge info is not checked.

### 3.3 Converter `basis_to_qlaph` (ours → quda_laph)

- **Input:** our basis, little-endian f64 `[t][vector][xyz][colour][re,im]`, xyz = (x·n + y)·n + z.
- **Python:** `tools/basis_to_qlaph.py BASIS n T nv_in STUB [--nev N] [--stout-iter 0] [--stout-rho 0.0] [--sigma 1.0]` (memmap, numpy).
- **C++ twin:** `tools/basis_to_qlaph.cc` (same arguments; no numpy needed), for cluster nodes without numpy. It writes **byte-identical** files.
- The only change is the spatial transpose xyz → zyx (z-fastest → x-fastest), bit-for-bit. No phase is applied. Use `--stout-iter 0 --stout-rho 0.0 --sigma 1.0` and the same values in the task XML (`make_input.py` does this).
- **Test:** `tools/test_converter.sh [python3]` builds a random 4³×6 basis, checks every element (file[t][z][y][x][c] == basis[t][k][x][y][z][c]) and checks C++ == Python byte for byte. **PASS** locally and from the extracted package.
- C++ == Python was also checked on the real 48³ basis (levels 0-2: identical payloads; headers differ only in Nev). The 48³ basis (6.0 GB for 200 vectors) converts in 20 s with Python (measured); C++ took 0.26 s for 3 vectors, so about 17 s for 200 (extrapolated).
- **End-to-end validation:** with the converted `dev/w16/basis16`, quda_laph reproduces our perambulator table to 5.3e-12 (§5).

## 4. Output: perambulator files and the basis change

- **Files:** `FileNameStub.N`, one per (source time, source spin). IOMap ID `Laph--QuarkPeramb`. The header `<PerambulatorHandlerDataFile>` holds `<FileKey><SourceTime>`, `<SourceSpin>` (1..4), `<NumSpinComponents>` and the full smearing/action info.
- **Records:** uint32 key `code = (src_ev<<17) | (snk_time<<2) | (snk_spin−1)`. Value: int32 Nev plus Nev complex doubles, element i = v_i(t_snk)† · X(snk_spin)(t_snk).
  - X = M⁻¹ η with source η = γ4 (v_src(t_src) ⊗ e_spin) in the **Dirac-Pauli** basis, where γ4 = diag(1,1,−1,−1).
  - Mass normalisation, no rescaling.
- **Reader:** `tools/read_peramb.py` (numpy only):
  - `Perambulators(stub).block(t_src, t_snk)` → 800×800 `P[row, col]`, row = snk_spin·200 + snk_ev, col = src_spin·200 + src_ev ("raw": Dirac-Pauli, with γ4 on the source);
  - `.all_sinks(t_src)` → `[t][row][col]`;
  - `to_ours` / `from_ours`.
- **CLI:** `STUB info | block T_SRC T_SNK [--ours] [--save f.npy] | compare T_SRC OUR_TABLE --nt NT | write-table T_SRC OUT`.
- **Basis change to our convention** (openQCD/chiral gamma basis, source without γ4):

  ```
  P_ours = S† · P_raw · G4 · S        (4×4 spin matrices acting on 200×200 blocks)
  G4 = diag(1, 1, −1, −1)             S = (1/√2) [[1, −1], [1, 1]] ⊗ 1₂,   ψ_DP = S ψ_openQCD
  ```

  S follows from the two gamma-matrix sets and is unique up to a phase, which cancels in S†…S. The transform is **verified numerically**: 5.3e-12 with it, 1.4 (i.e. completely different) without it.
- **Our table layout** (the kit's `compare.cpp`/`validate.py`): per sink time an 800×800 complex matrix, stored `[t][col][row]` with col = src_spin·200 + src_vec and row = snk_spin·200 + snk_vec. `write-table` produces exactly this.

## 5. Validation run (32×16³)

- **Setup:** gauge `dev/w16/0x527621`, Charm point (m0 = 0.15, c_sw = 1.769), t_src = 16, all 200 vectors × 4 spins, all 32 sink times, basis `dev/w16/basis16` converted.
- **Reference:** `dev/runs/base-charm-0.table`.

| Solver | Max relative column error | Median |
|---|---|---|
| MG (b16 / b32) | 5.31e-12 | 4.77e-12 |
| MG + deflation | 5.3e-12 | — |
| GCR single | 2.5e-11 | — |
| BiCGStab single / double | ≤ 3.8e-11 | — |
| BiCGStab half (patched) | 2.8e-11 | 7.4e-12 |
| GCR half (patched) | 2.7e-11 | 2.3e-11 |

All solvers agree with our perambulators to the solver tolerance.

## 6. Timing

### 6.1 Timers in quda_laph (StopWatch prints; `tools/parse_logs.py` extracts them)

- **Per batch:**
  - `fermion source set up in Dirac-Pauli basis in X` → **src**;
  - `Time for N inversions was X seconds` → **inv**;
  - `Inversions done: number of iterations = N`;
  - `Residual for src i = r`;
  - `this batch of projections onto Laph evs took X` → **proj**;
  - `Output of this batch to file took X` → **write**;
  - `inversion speed was X gflops`.
- **Per run:**
  - `Time to load gauge configuration`;
  - `LapH eigvec read time`;
  - `Time to set up clover term`;
  - `Inverter preconditioner time` (= MG setup);
  - `Total source set up time`, `Total time in inverter`, `Projection onto LapH eigvecs time`, `Total file writing time`, `Total time`;
  - `Device memory used`.
- **Seconds per 800 RHS (one source time, all sinks):**
  - without I/O: `per800_noio = (src + inv + proj) · 800 / n_rhs`;
  - with I/O: `per800_wall` = wall time between consecutive "Now starting computation" markers. `stamp.py` prefixes every line with its time, so this also covers untimed flushes and per-batch overhead.
  - Gauge read, eigenvector read, clover and MG setup happen once per process and are reported separately.
- **Batching facts:**
  - A batch never spans source spins, so N_v = 200 gives ⌈200/b⌉ batches per spin: 52 batches for b16, 28 for b32.
  - **Projection re-uploads all 200 host eigenvectors to the GPU in every batch** (6.4 GB at 48³). It costs as much as the inversion, so larger batches win twice.
  - The first batch of a new problem shape pays QUDA autotuning (and locally the PTX JIT). Keep the tune cache (`QUDA_RESOURCE_PATH`) and treat the first source time as a warm-up.
- **CLI:** `parse_logs.py [--csv] LOG…`.

### 6.2 Local 32×16³ roster (seconds per 800 RHS; source times 16 and 5; tune cache warm; machine shared, ±20% noise)

Iterations are outer iterations (MG: GCR outer).

| Run | Iterations | Max true residual | Peak device memory (QUDA) | per800 noio t16 / t5 | per800 wall t16 / t5 | inv / proj (t5) |
|---|---|---|---|---|---|---|
| mg-b16 | 5 | 1.4e-11 | 8.0 GB (pool) / 7.5 (no pool) | 50.6 / 51.2 | 51.9 / 52.5 | 22.1 / 25.1 |
| mg-b32 | 5 | 1.4e-11 | 14.7 / 14.1 | 34.9 / 42.1 | 36.4 / 43.6 | 21.2 / 17.1 |
| mg-b8 (no pool) | 5 | 1.4e-11 | 4.1 | – / 72.7 | – / 73.8 | 26.3 / 42.3 |
| mg-defl-b16 (64 vecs) | 5 | 1.4e-11 | 8.1 | 62.1 / 58.3 | 63.6 / 59.7 | 24.2 / 29.4 |
| mg-defl-b32 | 5 | 1.4e-11 | 14.8 | 47.1 / 36.6 | 49.1 / 38.0 | 19.5 / 13.9 |
| gcr-s-b16 | 40 | 7.4e-11 | 4.9 | 57.9 / 62.6 | 59.1 / 64.0 | 32.0 / 26.3 |
| gcr-s-b32 | **FAIL** (diverged, §7) | – | – | – | – | – |
| bicgstab-s-b16 | 21-24 | 9.9e-11 | 2.4 | 57.0 / 41.2 | 58.3 / 42.3 | 21.6 / 16.9 |
| bicgstab-s-b32 | 21-24 | 9.8e-11 | 4.3 | 34.6 / 33.5 | 35.9 / 34.8 | 20.5 / 10.7 |
| bicgstab-d-b16 | 21-24 | 9.998e-11 | 2.3 | 67.7 / 58.4 | 68.9 / 59.7 | 33.8 / 21.2 |
| bicgstab-h-b16 (patch) | 21-24 | 9.985e-11 | – | 55.2 / 45.2 | 56.5 / 46.5 | 16.6 / 24.5 |
| bicgstab-h-b32 (patch) | 21-23 | 9.7e-11 | – | 38.0 / 37.6 | 39.7 / 39.4 | 16.5 / 17.2 |
| gcr-h-b16 (patch) | 40 | 8.0e-11 | – | 53.1 / 52.4 | 54.4 / 53.5 | 24.3 / 24.2 |

- **MG setup:** 0.9 s warm; 115 s cold, including tuning and JIT. Deflated MG setup takes 14-95 s (TRLM).
- **File writing:** 0.6-0.8 s per 800 RHS; I/O is negligible.
- **Raw data:** `logs/w16-*.log`; CSV via `python3 tools/parse_logs.py --csv logs/w16-*.log`.

### 6.3 Local 48×24³ spot runs (Em1 κ and c_sw, field 0x526601 with its real APE LapH basis, t_src = 24, N_v = 200 in the projection)

| Run | RHS | Iterations | Max residual | Warm inv / proj per batch | Device memory | Extrapolated s per 800 RHS (this GPU) |
|---|---|---|---|---|---|---|
| mg-b4 (8 vecs) | 32 | 14 | 8.9e-11 | 0.97 s / 1.75 s | 11.8 GB (nvidia-smi 12.8) | ≈ 565 |
| mg-b2 (4 vecs) | 16 | 14 | 8.9e-11 | 0.52 s / 1.7 s | 7.6 GB (8.4) | ≈ 900 |
| bicgstab-s-b4 (4 vecs) | 16 | 93-95 | 9.5e-11 | 1.61 s / 1.83 s | 3.8 GB | ≈ 700 |

- **One-off costs:** gauge read 1.4-8 s; eigenvector read 13 s (200 × 32 MB); MG setup 8.5 s warm, 89 s cold; first cold batch 182 s (tuning).
- **Projection:** about 1.75 s per batch whatever the batch size. It is all-eigenvector re-upload bound, so at b4 it costs more than the inversion.
- **These are not A100 numbers.** On the cluster MG b16 needs 52 batches per source time, which amortises both the projection and the MG solve.

### 6.4 Half precision: answer

- `CUDASloppyPrecision` accepts only `single` or `double` (`quda_info.cc`). Half sloppy is **not available as shipped**.
- The optional 2-line patch (`patches-optional/0101`) enables it for BiCGStab and GCR. It then also sets the sloppy, precondition and eigensolver precision of the gauge and clover fields to half.
- Results stay correct (≤ 2.8e-11 against our table), with ~20-25% less inversion time locally (BiCGStab b16 at t5: 16.6 s vs 21.6 s). Projection is unchanged.
- MG is unaffected: quda_laph rejects anything but single sloppy for GCR_MULTIGRID and already runs the MG preconditioner in half.
- **Using the patch makes the code "QUDA-LapH + 1 local patch", not "as shipped".** It should be reported under that label, if at all.

## 7. Memory (needed for 48×24³ N_v = 200 on an A100-40GB)

Peak "Device memory used" (QUDA), memory pool off (`QUDA_ENABLE_DEVICE_MEMORY_POOL=0`).

**MG (blocks 4 6 6 6, 24 null vectors, NKrylov 24, MAX_MULTI_RHS buffers):**

| Volume | Formula | Measured points |
|---|---|---|
| 32×16³ (V = 131072) | 0.77 GB + 0.42 GB/RHS | b8 4.1, b16 7.5, b32 14.1 GB |
| 48×24³ (V = 663552) | **3.33 GB + 2.11 GB/RHS** | b2 7.56, b4 11.78 GB; matches the 32³ model scaled by volume (×5.06) |

- 40 GB card: b8 ≈ 20 GB, b12 ≈ 29 GB, **b16 ≈ 37 GB** (fits, about 2-3 GB headroom including the CUDA context of ~0.5-1 GB), **b32 ≈ 71 GB: does not fit.**
- The memory pool adds ~7% (8.0 vs 7.5 GB at w16 b16). The cluster kit therefore turns it off by default.

**Other solvers at 48×24³ (extrapolated from 32×16³ by volume, except the one measured point):**
- GCR (NKrylov 16): ≈ 1.5 GB/RHS → b16 ≈ 25 GB; b32 ≈ 48 GB, does not fit.
- BiCGStab: ≈ 0.6 GB/RHS → b32 ≈ 22 GB, fits. Measured 3.8 GB at b4 at 48³.
- Eigenvector read and host memory: 6.4 GB for 200 vectors at 48³, plus quda_laph's host buffers. 96 GB of host memory is ample.

## 8. Cluster kit (`cluster/`)

- **`package.sh OUTDIR`** → `qlaph-cluster.tar.gz` (41 MB) and `.sha256`. Current package: `cluster/dist/`. It contains:
  - git archives of QUDA c1224c5, CCCL 263dd82 and quda_laph e74c74b;
  - Eigen, CPM 0.40.2 and the OpenBLAS 0.3.28 tarball (no internet needed on the compute node);
  - `patches/`, `patches-optional/`;
  - `tools/`, including `basis_to_qlaph.cc` and `test_converter.sh`;
  - the scripts and `SHA256SUMS`.
- **`build.sbatch`** (zim / short, CPU node, 16 CPUs, 96 GB, 3 h: the limits already accepted for GPU276): runs `module load 2025 GCC/14.3.0 OpenMPI/5.0.8 CMake/3.31.8 CUDA/12.9.1`, then:
  1. verifies `SHA256SUMS`;
  2. builds OpenBLAS (DYNAMIC_ARCH, no LAPACK or Fortran);
  3. builds QUDA as in §1.1 (MAX_MULTI_RHS 32, MRHS 16,32);
  4. builds quda_laph with patch 0001;
  5. runs `ldd` checks, the CMake cache summary and the converter test;
  6. writes `build.sha256`.

  Knobs: `QLAPH_DRYRUN`, `QLAPH_CONFIGURE_ONLY`, `QLAPH_NOMODULE`.
- **`run.sbatch`** (2 h, submitted twice with half the roster each). Variables are in its header: `GAUGE`, `BASIS` (file or `compute`), `TSRC` (`submit.sh` uses `12,24,0`; the first is the warm-up), `ROSTER`, `ONLY`, `KEEP`, `DIMS`, `NEV`, `NV_IN`, `KAPPA`, `CSW`, `TUNEDIR`, `REF_TABLE`/`REF_TSRC`. Per run it:
  1. symlinks the gauge file;
  2. converts the basis once (always the C++ converter, the path rehearsed end to end);
  3. per roster entry: writes the XML, runs one fresh quda_laph process and samples GPU memory;
  4. writes a stamped log and calls `read_peramb info` (plus `compare` if `REF_TABLE` is set);
  5. writes `runs-<job>/summary.csv`.
- **`roster.txt`** (40 GB aware): mg-b16, mg-b12, mg-b8, mg-defl-b16 (128 vectors), mg4444-b16, gcr-s-b16, bicgstab-s-b16, bicgstab-s-b32.
- **`submit.sh`:** `GAUGE=… BASIS=… bash submit.sh` tests both job shapes, then submits the build and the two runs with `afterok`. `AFTER=<job>` also waits for the job that makes the inputs. A rerun adds only missing jobs. The GPU278 launcher calls it with the inputs of that campaign.
- **Rehearsals done:**
  - package extract plus `sha256sum -c`: OK;
  - `QLAPH_DRYRUN=1 build.sbatch` from the fresh package: BUILD PASS (`logs/cluster-build-dryrun.log`);
  - `QLAPH_CONFIGURE_ONLY=1`, i.e. a real offline QUDA configure from the package with MAX_MULTI_RHS 32: OK (`logs/cluster-build-configure-rehearsal.log`);
  - `QLAPH_DRYRUN=1 run.sbatch` at 48³ with the real basis: OK (`logs/cluster-run-dryrun.log`);
  - **real execution** of `run.sbatch` locally (`runs/cluster-rehearsal/`): `QLAPH_NOMODULE=1`, local binary, w16, TSRC 16,5, mg-b16 and bicgstab-s-b32. This took the C++ converter path; both entries finished, and the comparison against the reference gave 5.31e-12.
  - **First cluster build (GPU278 pilot, job 23675902, 19 Dec):** OpenBLAS, QUDA (MAX_MULTI_RHS 32) and quda_laph all compiled and linked with the PLEIADES modules in 40 minutes. The job then stopped at its own library check: the modules leave `LD_LIBRARY_PATH` alone, so the binary resolved the system's `/lib64/libstdc++.so.6` (no `GLIBCXX_3.4.31`) and did not find `libcublas.so.12` or `libcufft.so.11`. The two run jobs were cancelled by their dependency. Fix: `libpath.sh`, sourced by both jobs after `module load`, adds GCC's own libstdc++ directory and `$EBROOTCUDA/lib64` (the lines the race kit already uses on the A100 nodes).
  - **Still not run on the cluster:** `run.sbatch` (the first A100 execution of quda_laph).
- **PLEIADES access:** there is no SSH from this host. Copy the tarball and submit from a login node (or with the usual PowerShell route); results come back as `runs-<job>/` (logs, xml, summary.csv, kept perambulators).

## 9. Open issues and caveats

1. **GCR with batch 32 diverges locally** (`logs/w16-gcr-s-b32.log`, verbose rerun `logs/w16-gcr-b32-debug.log`).
   - RHS 0-15 converge normally (|r|/|b| ≈ 9e-5 after 14 iterations).
   - RHS 16-31 stall at 1e-3..5e-3, then break down after the first restart (n = 19 → 4e6 → NaN; QUDA "Solver appears to have diverged").
   - The split at exactly 16 = local `QUDA_MAX_MULTI_RHS` points to QUDA's handling of batches above MAX_MULTI_RHS in GCR, not to physics.
   - MG and BiCGStab at b32 are correct locally.
   - The cluster build has MAX_MULTI_RHS = 32, so b32 is a single block there. This is unverified, and gcr-s-b32 is left out of the cluster roster anyway (memory).
2. **Batches never span source spins.** Projection re-uploads all eigenvectors per batch. Both are part of quda_laph's cost as shipped; we report them, we do not fix them.
3. **First-run autotuning** costs minutes at 48³. Each job keeps its own tune cache and reports the first source time separately.
4. **"compute" eigenvectors are stout-smeared**, while ours are APE-smeared. Compare only with converted bases. The same smearing parameters must appear in the XML and the eigenvector headers.
5. In the native eigenvector test on w16 the "step 000" temporal plaquette printed by the smearing task differs from the read plaquette. This looks like the antiperiodic sign folded into the temporal links. Unverified, and it does not affect the 3D Laplacian or the perambulators (validated above).
6. **All fields used so far are synthetic** (gpu276 fields / dev/w16). `gpu277/em1field/qE_1` and `Em1like_1` had not appeared when this was written. Iteration counts on real Em1 configurations will differ.
7. **Local hardware:** RTX 5080 via JIT from sm_80 PTX and CUDA 12.0, so `MAX_MULTI_RHS` is 16 locally. Speed ratios between solvers are indicative only; A100 runs are the deliverable.
8. `read_peramb.py` needs numpy. If the cluster's python3 lacks it, `info`/`compare` in run.sbatch fail harmlessly (`|| true`); run them on a machine with numpy.

## 10. File index

| Path | What |
|---|---|
| `env-local.sh`, `build-quda-local.sh`, `build-qlaph-local.sh` | local environment and builds (`VARIANT=half` for the optional patch) |
| `run-local.sh NAME XML [TUNEKEY]` | one run under `flock gpu.lock`, cores 24-31, nice 10; `EXE=` override |
| `run-roster-local.sh LABEL ROSTER -- opts` | local roster (`REF_TABLE`/`REF_TSRC`/`REF_NT`, `ONLY`, `KEEP_OUT`) |
| `patches/`, `patches-optional/` | the quda_laph changes (complete) |
| `inputs/` | every XML and roster used |
| `tools/` | `make_input.py`, `basis_to_qlaph.{py,cc}`, `test_converter.sh`, `qlaph_iomap.py`, `read_peramb.py`, `parse_logs.py`, `stamp.py` |
| `logs/` | build logs, run logs (`*.log` time-stamped, `*.gpumem` nvidia-smi samples), roster outputs, cluster rehearsals |
| `runs/fields/`, `runs/ev/` | gauge symlinks; converted and native eigenvectors (w24: 6.0 GB) |
| `cluster/` | the PLEIADES kit and `dist/qlaph-cluster.tar.gz` |
