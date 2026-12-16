# What the comparison can establish

The [Knechtli group paper](https://arxiv.org/pdf/2603.20178) §II reports a
48 × 24³ ensemble with two dynamical quarks at half the physical charm mass.
The analysis reuses 200-mode perambulators and elementals measured on 4,080
configurations. Its scalar example uses seven profiles for each of three
operator choices including the chromomagnetic field. It also examines glueball
and mixing contributions and extracts energy levels. Matching 21 operators by
count alone does not reproduce those physics choices.

The [December report](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/KNECHTLI_BENCH.md)
used a generated gauge field, random orthonormal vectors and a restricted operator
set. Its i9-14900KF showed throttling. Its 4,525 ms vs 95.6 ms is a hypothesis
to investigate on the same saved bytes. The archive checksums cover two fields
and an openQCD tarball. None authenticate these table inputs.

## What to request from the data owner

1. For the report replay, request the seven original blocks or both original
   periodic charm arrays and the corresponding 14 operator files. Request the
   21 SHA-256 values independently. Keep the report run separate from any
   newly generated or real ensemble export.
2. For a real comparison, obtain the approved configuration ID, exact link and
   fermion boundary conventions, basis ordering, eigenvectors and smearing
   provenance, action, mass, solve and residual settings, spin convention,
   operator definitions including normalization and profile ordering, and the
   group's independent connected tables from the same calculation. Have the
   owner confirm the operator mapping below. If a matrix cannot be represented
   exactly, stop that cell and use an explicit dense-operator implementation.
   Do not truncate or replace an operator to make it fit.
3. Use a distinct directory per configuration. Report variability across
   configurations. Even successful agreement on all seven tables only validates
   the specified connected contribution for these time pairs.

## File contract

Each complex matrix is column-major, real then imaginary little-endian binary64,
with no header. n=800, h=400. The seven 10,240,000-byte blocks are F_b0.bin
through F_b5.bin, sinks 19 to 24 from source 16, and R_single.bin, sink 16
from an independent source 24 solve. Alternatively tau_per_charm_nev200_t16.bin
and tau_per_charm_nev200_t24.bin each contain 48 consecutive time blocks starting
at zero, 491,520,000 bytes each. The single uses the last forward block. Only
the six batch reverses are reconstructed as gamma5 F† gamma5 with signs + then −.

At each of t=16,19,20,21,22,23,24 supply ops_tT_diag.bin with T replaced by
the time, seven contiguous vectors of n real doubles (44,800 bytes), and
ops_tT_h.bin with fourteen h×h complex matrices (35,840,000 bytes).
The native sink order is seven real diagonals, seven Cross blocks with H at
upper right and −H at lower left, then seven Paired blocks with H on both
diagonal blocks. All other entries are zero. Files always contain sink form.
For the source, the driver swaps the diagonal spin halves and takes H†.
Every output at offset i + 21j is −Tr(A_i F B_j R), no averaging or extra
conjugation. Entry numbers start at zero.

## Independent on-site output check

Use the site's own code with these conventions. Supply single.bin with 441
complex doubles (7,056 bytes) and batch6.bin with six such tables in increasing
sink time (42,336 bytes). Use the same binary representation as above. These
are pre-averaging, connected-only outputs. Include site.json in that folder.
Fill each field from the site's actual records. input_sha256 is the digest of
the exact provider JSON file. The return is private and is never uploaded.

```json
{
  "configuration": "",
  "basis": "",
  "operator_order": "",
  "solver": "",
  "reference_code": "",
  "boundary": "",
  "precision": "",
  "input_sha256": "",
  "outputs": {"single.bin": "", "batch6.bin": ""}
}
```

Different reference codes can share input mistakes. Independently confirm
the provenance before drawing conclusions. A successful check alone cannot
establish that a particular ensemble was used.

## Outside this comparison

No Dirac solve, eigenvector construction, GPU transfer, disconnected diagrams,
glueball mixing, GEVP, fits, distributed run or complete configuration is timed.
A solver comparison needs identical links, source vectors, boundary conditions,
residual norms, reconstructions and projection work. Charge openQCD 2.4.3
deflation setup separately and amortize it over the same right-hand sides.
For QUDA compare on the same GPU, include setup, basis residency, PCIe traffic,
true residuals, convergence failures and projection. A100 and Hopper are
separate cells. See [PLEIADES hardware](https://pleiadesbuw.github.io/PleiadesUserDocumentation/hardware)
and [Slurm instructions](https://pleiadesbuw.github.io/PleiadesUserDocumentation/slurm/basics.html).
