# Four-source solution and projection check, 15 December 2026

**A full-vector residual alone does not establish accuracy of the projected
entries.** On this generated open field both solvers passed 1e-10. At t24
all 64 sampled complex values differed between the two solvers by more
than 1e-12 relative to the archived deflated solution. The largest absolute
difference was only 1.85e-14. Values as small as 7.35e-8 explain how large
relative gaps can coexist with small absolute differences. No solution is
treated as exact. The 1e-12 comparison is a diagnostic here, separate from
the solve stop and the CPU table test.

## Scope

- [#8](https://github.com/oussama-lassiri/bismuth/pull/8) at
  16dfac88779ddaff8024406a147e4074d10f5f02. Four separate bench_openblas
  processes on CPUs 1–4, Xeon 8573C VM, Rust 1.100.1, edition 2021,
  -O -C codegen-units=1 -C llvm-args=-align-all-functions=6.
- [Preserved openQCD 2.4.3 DFL_SAP_GCR exports](DIRAC_REPLAY_20261214.md).
  The full input diff found the local paths and the source count changed
  from the published 16-source template. Both the actual configuration
  and run log specify four. No fresh openQCD executable or paired timing.
- Open 48 × 24³, charm m0=0.15, CSW=1.769, same four spin-zero sources
  at t16 verified against generated basis bytes. The table stage instead
  calls for periodic input. These four vectors cannot replace any of the
  seven missing matrices.
- After each solve apply the full operator separately to each solution
  from both implementations, and measure full-vector difference relative
  to the corresponding deflated solution norm. The residual kernel is
  Bismuth's, independent of the recurrence but shared across the checks.
  The timer excludes these added checks. For each of the two slices use
  four spins and the first four generated basis columns per source.
  Use a compensated real and imaginary sum for each conjugate projection.
  Each comparison is 64 entries per slice, a tiny fraction of 800 × 800.
  No original ensemble, thermal record or full GPU projection.

| Run | Bismuth requested | Worst achieved | Matvecs / restarts | Setup ms | Solve ms | Max vector difference / norm |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1e-10 | 1.8201e-11 | 52 / 3 | 11504.2 | 26553.7 | 8.9340e-11 |
| 1 | 1e-10 | 1.6771e-11 | 52 / 3 | 7491.6 | 20883.7 | 8.9107e-11 |
| 2 | 1e-12 | 1.5963e-13 | 62 / 4 | 11720.8 | 29077.0 | 8.0808e-11 |
| 3 | 1e-13 | 1.3561e-14 | 65 / 4 | 8138.4 | 24897.3 | 8.0805e-11 |

The maximum openQCD full residual was 3.729e-11. The two nominal runs
differed even with the same executable and source bytes. Their relative
t24 Frobenius distance was 9.54e-10. Tightening Bismuth to 1e-12 and
1e-13 brought the distance between those two results to 7.21e-11, while
the distance to the archived openQCD projection stayed near 1.89e-8.
A tighter openQCD rerun and independent high-accuracy solve are required
to identify the source of the remaining difference. Do not rank the
unequal tolerances for speed. Next test fixed reduction order in the
multi-source BiCGStab solver. Do not weaken the full residual check.

## Reproduce

Apply [the driver patch](trials/dfl-projection.patch) to the exact
matched-sap.rs identified below. Build against the #8 rlib as bench_openblas.
Keep the four-column rhs.bin in the working directory. Recheck all hashes.
The first two runs used the original fixed tolerance version of the patch,
c94ef218b847bf26910f0b8c76ef9aeb218bf3a4ef83774a6fb97a57a012d398,
binary 659dabc4616f94b7aba6a65fa90918ecb32f823fb06451286fb67f3046908d9b.
Runs 2 and 3 use the configurable version with the hashes below.

```sh
taskset -c 1-4 ./bench_openblas matched --mode compare --bc opn --quark charm --nrhs 4 --nev 200 --tsrc 16 --cnfg "$FIELD_DIR" --prop "$PROP_DIR/Em1Opn_n1" --tolerance 1e-10
python3 check_dfl.py first.log second.log
```

[The log checker](check_dfl.py) refused eight malformed records including
nonfinite projections, duplicate and missing results, incorrect solution
distance, a failing residual and an empty log. Require an independent
check of the correct gauge, solver, source identity and process exit.

```json
{
  "libbismuth.rlib": "58390ef223a81c37db46750d6105fdef4c0463003dd6271065cb9b4a5c859dda",
  "bench_openblas": "8b43a60422e51e4c386a15b0d2e2a80602deb53fbc287b4e0e829c6666e6f19b",
  "Em1Opn_n1": "7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515",
  "rhs.bin": "f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5",
  "matched-sap.rs": "4e81eadc88625144613394f98448375f676af2dbf85937850cf07b05c199ce8a",
  "dflladder.rs": "a8f73844dfe7dc5cf4e5d54f76eeb3e6578d6bfef8583fe82f6e27199ad218b6",
  "ms4.in": "0694aa65c354116010d509993a5256d317c45bbd38a30a929fbe8624f2f6d4ed",
  "Em1Opn_.ms4.log": "9633d911c749763955206fa73f3c409c73bc47ce184e4ebae9afc9ecaefe7a2d",
  "Em1Opn_n1.s0": "9e2c338aa27b3b8406a8f29ac1228333a8d2bcf10d13777eaa80302cf061391e",
  "Em1Opn_n1.s1": "264b9ba11e526cc37ff114463703dc6829ae0235e9a8af32cf67105ddce96c63",
  "Em1Opn_n1.s2": "4cf2fe8bb560c04d400870d93af17f7aa24bea09b85e5314a790a483258a0030",
  "Em1Opn_n1.s3": "3b4b9d0adda282cfc46099330b2b7f191bccf007757b74359c328d38f01a95c4"
}
```

## Projection differences

The right side is the denominator. Right index -1 denotes the archived
solution. The last three coordinates identify the largest relative
difference, zero based. Counts are per 64 values.

```csv
left,right,t,relative_frobenius,max_abs,max_rel,rhs,spin,mode,count_gt_1e-12
0,1,16,9.769149347506437e-15,1.9438006978786608e-15,2.1213082669112277e-11,1,1,2,30
0,1,24,9.541595671857162e-10,1.4674985829778666e-15,7.2473698209047375e-9,3,0,0,64
0,3,16,7.897490440476758e-14,1.1313942101784585e-14,1.5157472234173207e-10,0,2,3,60
0,3,24,8.862443953612703e-9,8.34747090906561e-15,5.580202191313374e-8,2,1,1,64
1,3,16,7.791829589728664e-14,1.0179587533298566e-14,1.4407794418115861e-10,0,2,3,60
1,3,24,8.869639135350655e-9,8.375735279059739e-15,5.695534696104494e-8,2,1,1,64
2,3,16,8.607427247366442e-16,1.4238943420603286e-16,1.4368117986595747e-12,2,1,1,1
2,3,24,7.213460155569594e-11,8.54870895482742e-17,5.398965345088186e-10,2,1,1,64
0,-1,16,4.5421959405839173e-13,7.63516890536966e-14,1.3299941218857053e-9,2,1,1,60
0,-1,24,1.893348103829189e-8,1.8484274942789675e-14,1.1491389668220616e-7,0,0,2,64
1,-1,16,4.53325107484035e-13,7.700726139285238e-14,1.33039372566068e-9,2,1,1,60
1,-1,24,1.8805938231292312e-8,1.8145551750393255e-14,1.1365647235789024e-7,0,0,2,64
2,-1,16,4.554684404335631e-13,7.772085844524789e-14,1.310048524653476e-9,2,1,1,60
2,-1,24,1.885590408902618e-8,1.7383320107623788e-14,9.822556313462432e-8,0,0,2,64
3,-1,16,4.555093511332011e-13,7.774733075175477e-14,1.309480397796129e-9,2,1,1,60
3,-1,24,1.8860433923254667e-8,1.7358634836871786e-14,9.843555533878411e-8,0,0,2,64
```

## Raw controls

```text
Run 0 wall_s=44.987875394001094 load_before=3.94482421875,3.6953125,3.0654296875 load_after=2.94677734375,3.47216796875,3.01953125
RESULT what=gauge file=inputs/fields/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=3347 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=11504.2 hwm_mib=1981.4
RESULT bismuth rhs=0 true_rel_res=1.097375261625e-11
RESULT bismuth rhs=1 true_rel_res=1.820072329244e-11
RESULT bismuth rhs=2 true_rel_res=9.551081009010e-12
RESULT bismuth rhs=3 true_rel_res=1.206140441944e-11
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=26553.7 ms_per_rhs=6638.43 iters=52 restarts=3 solver_res=1.820e-11 independent_res=1.820e-11
RESULT hwm_mib=5031.7
RESULT openQCD rhs=0 true_rel_res=3.728678292301e-11
RESULT vector rhs=0 dfl_norm=3.074007894029772e-1 gap=2.746310814735449e-11 relative=8.933974503023350e-11
RESULT openQCD rhs=1 true_rel_res=3.596190033329e-11
RESULT vector rhs=1 dfl_norm=3.065990941448717e-1 gap=2.512964873353129e-11 relative=8.196256679629078e-11
RESULT openQCD rhs=2 true_rel_res=3.632243848433e-11
RESULT vector rhs=2 dfl_norm=3.080328350180758e-1 gap=2.525701501325319e-11 relative=8.199455428760080e-11
RESULT openQCD rhs=3 true_rel_res=3.629218369405e-11
RESULT vector rhs=3 dfl_norm=3.076323333520942e-1 gap=2.680165093152967e-11 relative=8.712234711965207e-11

Run 1 wall_s=35.11971631799861 load_before=2.94677734375,3.47216796875,3.01953125 load_after=2.70458984375,3.35595703125,2.99658203125
RESULT what=gauge file=inputs/fields/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=2016 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=7491.6 hwm_mib=1981.5
RESULT bismuth rhs=0 true_rel_res=1.080665865089e-11
RESULT bismuth rhs=1 true_rel_res=1.677092577726e-11
RESULT bismuth rhs=2 true_rel_res=9.702545441507e-12
RESULT bismuth rhs=3 true_rel_res=1.190649074000e-11
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=20883.7 ms_per_rhs=5220.93 iters=52 restarts=3 solver_res=1.677e-11 independent_res=1.677e-11
RESULT hwm_mib=5031.7
RESULT openQCD rhs=0 true_rel_res=3.728678292301e-11
RESULT vector rhs=0 dfl_norm=3.074007894029772e-1 gap=2.739151804930922e-11 relative=8.910685656503370e-11
RESULT openQCD rhs=1 true_rel_res=3.596190033329e-11
RESULT vector rhs=1 dfl_norm=3.065990941448717e-1 gap=2.500124339884715e-11 relative=8.154376146667208e-11
RESULT openQCD rhs=2 true_rel_res=3.632243848433e-11
RESULT vector rhs=2 dfl_norm=3.080328350180758e-1 gap=2.528543903661807e-11 relative=8.208683024046538e-11
RESULT openQCD rhs=3 true_rel_res=3.629218369405e-11
RESULT vector rhs=3 dfl_norm=3.076323333520942e-1 gap=2.668788319629484e-11 relative=8.675252989662103e-11

Run 2 wall_s=47.927922847000445 load_before=4.6328125,4.0859375,3.4345703125 load_after=3.15234375,3.763671875,3.35498046875
RESULT what=gauge file=inputs/fields/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=2978 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=11720.8 hwm_mib=1981.5
CHECK required=1.000000000000e-12
RESULT bismuth rhs=0 true_rel_res=8.790741856890e-14
RESULT bismuth rhs=1 true_rel_res=1.037770346881e-13
RESULT bismuth rhs=2 true_rel_res=1.596327060136e-13
RESULT bismuth rhs=3 true_rel_res=4.971547253806e-14
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=29077.0 ms_per_rhs=7269.24 iters=62 restarts=4 solver_res=1.596e-13 independent_res=1.596e-13
RESULT hwm_mib=5031.7
RESULT openQCD rhs=0 true_rel_res=3.728678292301e-11
RESULT vector rhs=0 dfl_norm=3.074007894029772e-1 gap=2.484031818059210e-11 relative=8.080759398450495e-11
RESULT openQCD rhs=1 true_rel_res=3.596190033329e-11
RESULT vector rhs=1 dfl_norm=3.065990941448717e-1 gap=2.407129744975227e-11 relative=7.851066069483655e-11
RESULT openQCD rhs=2 true_rel_res=3.632243848433e-11
RESULT vector rhs=2 dfl_norm=3.080328350180758e-1 gap=2.453134605642421e-11 relative=7.963873739299475e-11
RESULT openQCD rhs=3 true_rel_res=3.629218369405e-11
RESULT vector rhs=3 dfl_norm=3.076323333520942e-1 gap=2.435039288325869e-11 relative=7.915420533962193e-11

Run 3 wall_s=39.60540725899955 load_before=3.15234375,3.763671875,3.35498046875 load_after=2.666015625,3.5595703125,3.30322265625
RESULT what=gauge file=inputs/fields/cnfg/Em1Opn_n1 dims=[48, 24, 24, 24] load_ms=2476 plaq_file=1.646448992801989 plaq_bismuth=1.646448992801989 plaq_diff=0.000e0 plaq_per_colour=0.548816
RESULT what=cpu_setup bc=opn quark=charm m0=0.15 nrhs=4 threads=4
RESULT setup_ms=8138.4 hwm_mib=1981.5
CHECK required=1.000000000000e-13
RESULT bismuth rhs=0 true_rel_res=9.862761950423e-15
RESULT bismuth rhs=1 true_rel_res=1.154645378512e-14
RESULT bismuth rhs=2 true_rel_res=1.356121513075e-14
RESULT bismuth rhs=3 true_rel_res=1.330011322342e-14
RESULT what=cpu_solve bc=opn quark=charm nrhs=4 solve_ms=24897.3 ms_per_rhs=6224.33 iters=65 restarts=4 solver_res=1.356e-14 independent_res=1.356e-14
RESULT hwm_mib=5031.7
RESULT openQCD rhs=0 true_rel_res=3.728678292301e-11
RESULT vector rhs=0 dfl_norm=3.074007894029772e-1 gap=2.483949449919025e-11 relative=8.080491448129532e-11
RESULT openQCD rhs=1 true_rel_res=3.596190033329e-11
RESULT vector rhs=1 dfl_norm=3.065990941448717e-1 gap=2.407119585743253e-11 relative=7.851032934252117e-11
RESULT openQCD rhs=2 true_rel_res=3.632243848433e-11
RESULT vector rhs=2 dfl_norm=3.080328350180758e-1 gap=2.453866197247970e-11 relative=7.966248783523271e-11
RESULT openQCD rhs=3 true_rel_res=3.629218369405e-11
RESULT vector rhs=3 dfl_norm=3.076323333520942e-1 gap=2.435148538068081e-11 relative=7.915775664845288e-11
```
