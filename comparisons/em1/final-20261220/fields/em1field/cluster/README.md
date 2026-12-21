# Continue Em1-like HMC streams on the cluster (one 64-core node, SLURM)

Files: `build.sh`, `run.sbatch`, `Em1like.in.template` (identical to `../stage2/Em1like.in.template`).

## 1. Build (once, about 1 min)

```bash
mkdir em1hmc && cd em1hmc
cp /path/to/em1field/cluster/{build.sh,run.sbatch,Em1like.in.template} .
cp /path/to/em1field/openQCD-2.4.3.tar.gz .   # or let build.sh download it (sha256 is checked either way)
bash build.sh "$PWD"                         # loads: 2025 GCC/14.3.0 OpenMPI/5.0.8
```

- The build uses 64 MPI ranks, process grid 8x2x2x2 and local lattice 6x12x12x12, with one OpenMP thread per rank. The SAP block size 6 6 4 4 fits both this grid and the local 16-rank grid, so the input files are identical.
- For a different grid, set `NP0 NP1 NP2 NP3` in the environment before running `build.sh`. NP0 must divide 48 and NP1..3 must divide 24. The local lattice must stay divisible by the SAP blocks (6 6 4 4); otherwise change `bs` in the template.
- Run `build.sh` on a login node, or wrap it in a short job if compiling there is not allowed.

## 2. Run

Continue stream 1 from the latest local configuration:

```bash
sbatch --export=ALL,START=/path/em1field/Em1like_1,STREAM=s1c1,SEED=91001,NTR=120 run.sbatch
```

Start the independent stream 2 from the quenched configuration qE_2. This first does 2 trajectories at κ = 0.1300, then production at κ = 0.13270:

```bash
sbatch --export=ALL,START=/path/em1field/stage1/qE_2,STREAM=s2,SEED=92001,NTR=120,RAMP=1 run.sbatch
```

- Each job starts a *new* qcd1 run (`-c`, not `-a`) from the given configuration with a new seed. The process grid changes (16 → 64 ranks), so the RNG state cannot be carried over anyway. The Markov chain still continues correctly from the configuration.
- Use a **new SEED and STREAM name for every job**. Chain jobs by passing the newest `runs/<STREAM>/prod/cnfg/<STREAM>n<k>` as START of the next job.
- `NTR`: qcd1 has no wall-clock stop. Locally, 16 ranks on 8 cores need about 550 s per trajectory plus about 40 s per Wilson-flow measurement. Measure the 64-core rate from the first job's log (`Time per trajectory`) and size NTR to fit 12 h. A job killed at the time limit still leaves every configuration saved so far (every `DCNFG` = 2 trajectories).
- Outputs, in `runs/<STREAM>/prod/`:
  - `cnfg/<STREAM>n<k>`: exported configurations after trajectory 2k.
  - `log/<STREAM>.log`: dH, acceptance, plaquette, solver iterations, timing.
  - `dat/<STREAM>.ms.dat`: Wilson flow every 2 trajectories. Analyse with `../tools/flow.py <file> 663552`.
- Test the script without running anything: `DRYRUN=1 START=... STREAM=... SEED=... NTR=... bash run.sbatch`.
- If `srun` is not set up for MPI on the cluster, pass `LAUNCH="mpirun -n 64 --bind-to core"`.

## Thermalization warning

In stream 1 the plaquette plateaued after about 32 production MDU. t0/a² took much longer:
- it stayed at about 2.0 (8% high) for the first 16 production MDU;
- it reached 1.85-1.87 only after about 60 MDU (published value 1.8486(7)).

So a new stream from `qE_2` (`RAMP=1`) needs about 60-70 MDU, i.e. 30-35 trajectories, of thermalization. Discard those trajectories, judging by the t0 history in `dat/<STREAM>.ms.dat` (`../tools/flow.py`), before using its configurations. Continuing stream 1 from `Em1like_1` or `s1c1n1` needs no extra thermalization.

## Local rehearsal performed

`build.sh` was run locally (MPICH instead of OpenMPI, no `module` command) and built the 64-rank qcd1 and ms3. `run.sbatch` was run with `DRYRUN=1` in both modes, and once for real with the local 16-rank launcher and binary: 2 trajectories continuing from `Em1like_1`, both accepted (see `../FIELD.md`, "Rehearsal of the cluster recipe"). Not rehearsed: `module load`, `srun`, and 64 ranks.
