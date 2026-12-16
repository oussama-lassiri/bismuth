# December input recovery · 14 December 2026

**The 800 comparison remains open.** No historical perambulator bytes were
available on this host. We have no new 441-entry or six-table timing,
cancellation verdict or scientific result. Keep the hardware gate unchanged.

## Three different kinds of evidence

1. **Verified bytes.** Rebuilt both 382,205,976-byte fields from [field.rs](field.rs)
   at 6637945. Both hashes match the [run manifest](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1/results/inputs.sha256).
   The downloaded [openQCD 2.4.3 archive](https://luscher.web.cern.ch/luscher/openQCD/openQCD-2.4.3.tar.gz)
   also matches. The first 663,552 bytes of the slice 16 basis reproduce
   [the separate one-vector CPU input](solver.sha256). They do not contain a solve.
2. **Rebuilt inputs with no historical digest.** Two fresh processes produced
   identical bytes for seven basis matrices, 14 operator files and the six
   generated 1300 control files. The BUW CPU 3.1 generator independently
   reproduced the same six files using the same Rust generation algorithm.
   These operators use the report's seeded basis and mode-index profiles.
   There is no digest for the original operators in either published manifest.
3. **Scientific data.** The [published study](https://doi.org/10.1103/rs22-dx23)
   describes 200 distillation vectors and 4,080 configurations with measured
   perambulators in Sec. II. Its Data Availability section directs requests
   to the authors. The report's seeded gauge field and orthonormal vectors
   cannot substitute for them. Obtain an authorized configuration ID, matched
   perambulator blocks and elementals, profiles, operator conventions and
   unaveraged reference values. Solver comparisons also need the gauge file,
   sources, action, boundary conditions, stopping criterion and setup budget.
   Never assume the paper used our 21 by 21 table or source times.

## Recover the original CPU work

The [harness archive](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1/README.md) excludes the data.
Start on the original machine or its backup under the recorded
`bismuth-knechtli-em1/data`. First retain the original directory and record
source paths, machine and hashes. The committed [binary and source hashes](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1/results/artifacts.sha256)
do not authenticate the outputs. Check both direct files and source slices
when present. Read little-endian complex binary64 in column-major order.

| Required stored bytes | Source in data | Slice indices |
|---|---|---|
| F_b0 through F_b5 | tau_per_charm_nev200_t16.bin | 19 through 24 |
| R_single | tau_per_charm_nev200_t24.bin | 16 |

Each source file is 491,520,000 bytes. Read 10,240,000 bytes at offset
`slice * 10240000` for each matrix. Total payload is 71,680,000 bytes.
Alternatively take the seven direct matrices from `s3_nev200`. Verify
`F_single.bin` equals `F_b5.bin`. Rebuild only the six batch reverses by
conjugate transpose with gamma5 signs (+ for modes 0–399 and − for 400–799)
on both sides. Compare all stored batch reverses byte for byte, including
signed zeros. Preserve the independently solved single reverse.

The [GPU log](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1/results/s1_gpu_per_charm_nev200.log)
and [prep log](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1/results/s3_prep_nev200.log) give the forward Frobenius
norm 3.651e-4, discrepancy 3.817e-12 and relative discrepancy 1.045e-8.
These rounded values can reject inconsistent files. Passing them cannot
establish provenance. For each of the 14 operator files, keep original bytes
if different and explicitly record missing hashes. Do not mix in cached
vendor references. Recheck all 441 and 2,646 entries independently before
ranking. The 4525.449 vs 95.638 ms report has yet to be reproduced.

The separate offline recovery utility was tested with temporary file fixtures.
All 28 files survived byte comparisons through both source routes. Missing
independent reverse, generated single reverse, inconsistent copies, incorrect
batch reverse, truncated and nonfinite inputs were rejected. A test double
isolated the file operations from the report fingerprint checks. Positive
validation against historical matrices remains outstanding.

## Reproduction record

Use the [original numerical source and matched flags](REPRODUCE.md)
at 4c86b70c92ce08159545c24aeec1f1d946e952dd and
[archived harness](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/src/bin/bench_knechtli_em1.rs)
at a62b6a01031b18a9c609d12f0bdd1cf24fcd830a. The harness SHA-256 before
instrumentation is d8a5cb44986cf893973852d230b9f57ad92840454653e33fe0827ff4aad30dca.
Use a scratch copy. In stage_prep after saving the banks and before the
first tau read, add a branch to dump the basis in contiguous chunks of
41,472 × 200 complex values for each slice. Put the original tau-dependent
block in the else arm. Leave the generated 1300 section after the branch.
Do not pass dummy matrices to the single or batch path.

Local build used x86-64 Xeon Platinum 8573C, rustc 1.100.1
(20ddd01716a87c0fcf06ae4752d85a4abc15bcdf), edition 2021, -O,
codegen-units=1 and llvm-args=-align-all-functions=6. The preparation
command on four assigned cores was

```sh
./bench_openblas prep --nev 200 --tsrc 16 --tsnk 24 --cnfg cnfg --data first --gen1300 1 --banks 1
```

Repeat into a new directory. NumPy 2.3.5 checked full orthonormality,
all diagonal profiles, cross versus paired blocks, anti-Hermitian symmetry
and all weighted profiles. Separately reconstruct spatial links directly
from the odd-site records. Apply centered gauge-covariant differences to
modes 0, 2, 21, 113 and 199 and form the Pauli blocks. The last column gives
the maximum absolute error for that independent subset. No vendor library
enters production. No speed or GPU claim.

```text
f6d744815943ff45631f6752be5e00837617ea567761c92ad86ef67a64a3d173  field/bench_openblas
db13f7a701d5718dd4cfa0b76855282796a3e2d4c93c1e77af956ea2d2becd86  prep/bench_openblas
888e6b1c34718edc4f821970d4bf0339c06eaa573977532d06d135b30e39f401  pilot-gen/bench_openblas
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  cnfg/Em1Opn_n1
1a0286f297d18a2c30444d75b31296c5f7f8b7a6c05f8fe5bf239c061ef8cb84  cnfg/Em1Per_n1
56c3b618438947753668374461efc82ec69ba3414a75d73b25dffd6ee5543dca  rhs.bin
02554de054f152710ca9e5f8df45512ffc3c07a8723ff6c13f4f206de4334f0c  basis_t16.bin
657d42859fbd37f9a1b914ebfc1a8b49407278d22b848077016236277b9688eb  basis_t19.bin
757dcae73c544cf4a45783f80c8968baa1fe2dcdeee004a5d8e66f8dfd8bb081  basis_t20.bin
86b6d2207cf837d54523173df10b8a6b91d40423dd16f2f5b96ee94fc1192312  basis_t21.bin
0e536708c4d83635f8930dad3b8ac318d1980b76edbe3561bdf42429500c189c  basis_t22.bin
b028e73d582c152a209401258f7ffb79d1aae3fda64cf3bcab1e668a993709bc  basis_t23.bin
24a237122211e206b353be061c38a36756b8004bf21e79bc9b3b81e0813d4117  basis_t24.bin
1385eabfde52bf77e61ca9e823278697fe47150a0e4e7951f976d678c6bfaa17  s3_nev200/F_gen1300.bin
8b573c5846f82eb6a36fea4fa8878d5254c9e39a5ff00f26838d99411073b291  s3_nev200/R_gen1300.bin
6eabc3b5e2a9f97151dc98ddef3e4b3f3536a47b1c036dc4dd4032873ff0af9c  s3_nev200/ops_gA_diag.bin
db8fab034a7dbf4704f9e02e54b5e61d1fa1250c258c9c0774ea4ed42808a3a4  s3_nev200/ops_gA_h.bin
9f6401f879cbb86ecaaa5d1217433ae5b89b9a665f69490277bb178067f62510  s3_nev200/ops_gB_diag.bin
dfd58cd18fd3459d8c5534653a31f97bb4136977ce75df5b4dc8e07f5e48af15  s3_nev200/ops_gB_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t16_diag.bin
e0fdd452fce17cc75f46701b26881c74c14c64477dfa382681698cf17589dd4f  s3_nev200/ops_t16_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t19_diag.bin
82e75295968dfcf3b0e62c62e08ca4522900edf987a5d5c43619c6a18c9ddda1  s3_nev200/ops_t19_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t20_diag.bin
a25fce4af585171bcb93139baae13f56716791b6d6b225c6f5af63768cd66f40  s3_nev200/ops_t20_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t21_diag.bin
754c5e2dc264f228c8b704e0ec4796bdb0ee0c834c7a7b57b3eb6e20f8e91961  s3_nev200/ops_t21_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t22_diag.bin
2aa775ea66d41e1a41fba3ddc7880fc5564c17e18b09970dff9f58a11dc25ebf  s3_nev200/ops_t22_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t23_diag.bin
277001415fd05de54f924822eb513adfa435265e1e0cd613dc65d23b49514cce  s3_nev200/ops_t23_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  s3_nev200/ops_t24_diag.bin
1951e44be84570c23031798024cbf4d0f68edfc90ffeead3045d34b47c2aefb7  s3_nev200/ops_t24_h.bin
t=16 gram=1.732e-14 anti=2.02e-17 diag=1.11e-16 weighted=3.879e-18 independent=1.263e-17
t=19 gram=1.332e-14 anti=1.973e-17 diag=1.11e-16 weighted=3.879e-18 independent=1.359e-17
t=20 gram=1.754e-14 anti=2.009e-17 diag=1.11e-16 weighted=5.486e-18 independent=9.384e-18
t=21 gram=1.588e-14 anti=2.368e-17 diag=1.11e-16 weighted=3.576e-18 independent=1.293e-17
t=22 gram=1.621e-14 anti=2.085e-17 diag=1.11e-16 weighted=3.576e-18 independent=1.109e-17
t=23 gram=1.643e-14 anti=2.367e-17 diag=1.11e-16 weighted=4.337e-18 independent=1.063e-17
t=24 gram=1.377e-14 anti=2.244e-17 diag=1.11e-16 weighted=5.222e-18 independent=1.394e-17
control sizes and finite values OK
```


## Public-location recheck · 16 December 2026

The archive was rechecked directly. The harness at
`a62b6a01031b18a9c609d12f0bdd1cf24fcd830a` has blob
`4467879a70ed129ed763e07f738aede51080aecb`. Its committed
`results/inputs.sha256` has blob
`d36446f5c5c5e38bfb9c3523a2e084f33e5fbb8b` and contains exactly three
digests: `Em1Opn_n1`, `Em1Per_n1` and the openQCD 2.4.3 tarball. It does
**not** authenticate `F_b0..F_b5`, `R_single`, either tau file, operator
banks or vendor references.

Exact-name GitHub code and commit searches for `F_b0.bin`,
`R_b0.bin`, `F_single.bin`, `tau_per_charm_nev200_t16.bin` and
`bismuth-knechtli-em1`, followed by a general web search for those names,
found no public matrix payload or checksum manifest beyond this repository's
report and archive. This is negative search evidence, not proof that no backup
exists. The seven independent blocks therefore remain a local-host/backup
recovery item; generated replacements remain inadmissible for reproducing the
14 December table result.
