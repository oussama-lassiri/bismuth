# Wuppertal CPU table pilot, 15 December 2026

Use this folder on an authorized x86-64 Linux allocation. Keep all data on site.
The pilot measures 441 complex entries or six complete 441-entry tables. It
does not measure Dirac solves, GPU execution, or a full physics configuration.
The tested v4 benchmark is unchanged, including draft #14. The new tools
only prepare and check the files. No data or vendor software is bundled.
No job is submitted automatically.

## First check the package

From the extracted outer folder run the commands below. The tests use
generated data in temporary storage and need Python, NumPy and about 1.5 GB
free local scratch. Set TMPDIR to private scratch if necessary.

```sh
sha256sum -c SHA256SUMS
python3 test_restore_tables.py
```

Enter the pilot folder for its smoke and benchmark instructions in README.md
and PILOT_3_1.md. Check its own SHA256SUMS. The standard build expects LP64
symbols. An authorized CPU allocation and at least one supported runtime
are required. Do not mix ABIs, machines, compiler flags or CPU placements.

## Prepare a complete input set

Skip reconstruction if a verified complete set already exists. Otherwise
run one of these commands from the outer folder, using absolute site paths.
The target must be new and its parent must exist. Keep source files unchanged.

```sh
python3 restore_tables.py --blocks "$BLOCKS" --operators "$OPS" --expected "$HASHES" --out "$ROOT"
python3 restore_tables.py --tau "$TAU" --operators "$OPS" --expected "$HASHES" --out "$ROOT"
```

- BLOCKS must contain F_b0.bin through F_b5.bin (t19 through t24 from t16)
  and R_single.bin (t16 from the independent t24 solve). Each file is
  10,240,000 bytes of column-major little-endian complex FP64.
- Alternatively TAU contains tau_per_charm_nev200_t16.bin and
  tau_per_charm_nev200_t24.bin, 48 blocks each in the archive's time order.
- OPS must contain ops_t16_diag.bin and ops_t16_h.bin, and both files for
  every time t19 to t24. HASHES is a separate JSON object from the input
  provider with 21 basename to lowercase SHA-256 pairs covering the seven
  blocks and fourteen operator files. The keys for TAU are the extracted
  block names above. Omit --expected only for unverified staging.
- The archive uses the last forward block for the single and batch. Only
  the batch reverse blocks are derived with gamma-five Hermiticity. Never
  substitute an inferred reverse for the independently solved single.
  Review the warning if they coincide exactly.

## Check the returns

From the pilot folder follow README.md for two independent runs of each
case, using --data "$ROOT" for both supplied cases. Run the existing
review.py for timing and numerical eligibility. From the outer folder
repeat the following command for each pair of supplied cases.

```sh
python3 check_staging.py "$ROOT" "$SINGLE/return" "$BATCH/return"
```

This checks all 28 input hashes. Validate the external manifest, operator
definitions, configuration identity, solver settings, clocks and permission
to share any results separately. The stage script can reconstruct layout.
It cannot recover lost inputs or authenticate their origin. The archived
driver used here is src/bin/bench_knechtli_em1.rs at
a62b6a01031b18a9c609d12f0bdd1cf24fcd830a.
