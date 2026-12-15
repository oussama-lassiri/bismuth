# Streaming related meson projections on a six-CPU allocation

15 December 2026. **Development controls only.** No original Stage 1 perambulators, authenticated Wuppertal ensemble, i9 gate or native GPU comparison. See [the archived runner and logs](https://github.com/oussama-lassiri/bismuth/tree/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1) and the [research workload](https://arxiv.org/abs/2603.20178). All numbers are complex FP64. Times are milliseconds per complete call, including six tables where indicated.

## What changed

- Base is [#13](https://github.com/oussama-lassiri/bismuth/pull/13) at `e65410f7961260b261f4708f6e236c45857116c5`. Verified all 24 library blobs. This is the latest table draft. An accepted binary from the original hardware was unavailable.
- Reject trial. Independent tasks materialized each related block in parallel. Screen single 318.635 to 296.099 ms, but batch 2232.393 to 2337.900 ms with two losses in four pairs. Large run variation. Exclude the entire flow series from time comparisons because reference work overlapped it.
- Stream is [#14](https://github.com/oussama-lassiri/bismuth/pull/14) at `a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a`. Store a slot and signed quarter turn for each redundant Cross. Reconstruct only the current tile in the trace and both verification paths. No change to public API, relation test, trigger, reduction order or exact accumulator. Release suites passed 63/63 on base and 64/64 on stream. New odd-half cancellation test compares all 64 entries bitwise including zero signs. All stream captures matched the corresponding base capture byte for byte.

| Series | Cell | Base ms | Stream ms | Paired stream wins | Peak MiB base / stream |
|---|---|---:|---:|---:|---:|
| clean | 800 related single | 317.892 | 302.522 | 4/4 | 401.7 / 265.9 |
| batchAB | 800 related six | 1907.276 | 1735.985 | 4/4 | 843.6 / 707.7 |
| repeat | 260 partial | 11.971 | 11.082 | 4/6 | 49.7 / 41.6 |
| repeat | 516 one-sided | 69.479 | 65.748 | 5/6 | 183.5 / 167.2 |
| repeat | 772 related | 159.855 | 137.179 | 6/6 | 405.4 / 278.3 |
| boundary | 800 unrelated | 350.872 | 333.488 | 3/4 | 401.8 / 401.8 |
| boundary | 1300 generated | 1114.254 | 1002.393 | 3/4 | 1051.5 / 1051.7 |

These are medians of separate process medians, with no removal of slow samples. Several controls change sign, including n=260 in the first two pairs. The 1300 comparison has large slow outliers. The single and batch gains clear 3% in this development series. Individual pairs do not all clear 5%. No gate pass or broad speed claim.

## Rival comparison

The screen tested both vendor schedules. Outer OpenBLAS was faster by median in every tested cell. The direct vendor series repeated that schedule against the final stream binary. The same 441 outputs are requested per table. The vendor adapter materializes full banks and uses ZGEMM without Bismuth's exact repair. It cannot certify the exact cancellation contract. Independent strict accuracy is necessary for application-level comparison.

| Matched series | Stream ms | OpenBLAS outer ms | Peak MiB stream / outer | Strict errors |
|---|---:|---:|---:|---|
| vendor single | 296.122 | 228.392 | 265.9 / 548.6 | Both miss 3 of 441. No strict winner |
| vendor six | 1689.257 | 1385.254 | 707.8 / 990.5 | Both pass 2646. OpenBLAS faster 4/4 |
| controls 1300 | 1033.872 | 1176.091 | 1051.6 / 1429.5 | Both pass 441. Split 1/2, unresolved |

Use the same data and six-CPU budget. Recheck oneMKL, upstream OpenBLAS 0.3.34 and BLIS separately on original hardware. The 4525 vs 95.6 ms report cell is still open.

## Why the strict single fails

The [checker](check_tables.py) decomposes component matrices into signed 20-bit digits. Inner products of at most 650 terms fit the 53-bit binary64 significand. Recombine digit products in extended precision, then contract in 512-element chunks. This is a numerical reference, not an exact final oracle. Direct dense extended complex products independently confirmed each miss. A fresh small full-matrix test checked all 2646 entries across six generated pairs against a direct trace. Its worst relative difference was 8.32e-18. Corrupting capture index 427 gave a failing exit and reported that exact index.

For a separate untimed diagnostic the same #13 library exported the stored dense slots. The captured table still matched the timed binary. Decode each binary64 component as a signed integer times a power of two, sum products as exact integers and round each final component once. The middle columns below divide absolute differences by reference magnitude. Projection compares that dot to the independent reference, trace compares that dot to production, total compares production to the reference. Magnitudes need not add. Each projected dot by itself already misses the strict 1e-12 tolerance. Changing only final accumulation cannot repair the three.

```csv
index,exact_trace_re,exact_trace_im,projection_rel,trace_rel,total_rel
139,0.0387696796930795673,1.7505192958989826e-14,1.12232479789e-12,2.78488731399e-13,1.03664782608e-12
427,-3.57563751898575109e-16,-2.09785207972303471e-06,9.96656541398e-11,1.23367661569e-10,1.33077472146e-10
428,-3.08515108395418388e-16,-5.22786663981856129e-05,9.75952173117e-12,2.04414290033e-11,3.01932370935e-11
```

A precision sensitivity check on those three failures rounded each extended projection component to FP64, then retained 0, 4, 8 or 11 additional bits of residual before the extended trace. Four extra bits barely passed, eight offered more margin. These are selected failing cells, without timing, independent holdout validation or any production policy. Never use these indices for dispatch. A future general correction must preserve exact fallback, test both components and account for recomputation cost.

```csv
index,extra_bits,rel_error
139,0,7.58473731107467e-14
139,4,4.73171389515294e-15
139,8,1.25594612203775e-16
139,11,6.28439897704105e-17
427,0,2.75281583010585e-12
427,4,9.68174593587899e-13
427,8,1.1185997347322e-13
427,11,9.93562725668145e-14
428,0,1.05484961124562e-12
428,4,6.53110677210325e-14
428,8,7.98206324945428e-15
428,11,9.78618309475661e-15
```

## Reproduction and missing controls

Intel Xeon Platinum 8573C, Linux x86-64, nine available logical CPUs. Timed processes used CPUs 1–6. Rust 1.100.1, edition 2021, `-O -C codegen-units=1 -C llvm-args=-align-all-functions=6`. Each source tree was built as an rlib then linked into the same BUW v3.1 bench_openblas source. The starting runner SHA-256 was `fab17b3cd381b59d14b902d550ea657430e39a7d81c87552ea278c269fa58488`. Only the four symbol strings for cblas_zgemm and openblas_get_config, set_num_threads and get_num_threads gained the SciPy prefix. OpenBLAS 0.3.30 SkylakeX LP64 SHA-256 `8fb864c29cac4b25f6e2c139491ea96f2724dde42d51394f84e9c4a622e34790`. Only the benchmark loaded it. Original archived 0.3.34 was unavailable. NumPy 2.3.5 was used outside timings.

Each row below is one fresh process in execution order within the series. Reverse engine order on odd rounds. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to one before process start. Supply KB_OPENBLAS with the LP64 path. Vendor thread settings are then set and queried. Outer uses six workers with one thread per call and inner uses one six-thread call. Ignore historical hardcoded 24 in the mode names. Input loading, allocation and warmup appear in whole process time. The timed calls reuse workspace after one warmup. Peak is process VmHWM. No isolated allocator metric or thermal counters available. No host settings changed.

```sh
taskset -c 1-6 "$build/bench_openblas" tables --engine "$engine" --kind "$kind" --data "$root" --nev "$nev" --n "$n" --round "$round" --reps "$reps" --capture "$capture"
OPENBLAS_NUM_THREADS=4 taskset -c 1-4 python3 check_tables.py "$root/s3_nev$nev" "$n" "$check_kind" "$fresh_directory" "$capture"
```

Use engine bismuth for base, trial and stream. Vendor uses the corresponding ob-outer or ob-inner label with the base runner. Kind is single except batch6. For generated 1300 use single with nev 200 and checker kind control. Otherwise nev is n/4. Reps equals the number of samples in the row. The single substitutes profile F and R with regenerated t24/t16 operators. Batch uses the six recovered substitute pairs and t19–24/t16. Unrelated uses the original profile operators. Holdouts use NumPy default_rng with seed 128038+n and reversed pairs of opposite signs. The 516 source bank has independent Cross matrices.

The private evidence bundle `Bismuth-table-controls-20261215.zip` SHA-256 `1b1e525bacb01885bbe2e16719b4466dc519e09c9d6aeab5718719ec66d93c3d` retains all 156 process records, distinct output bytes and per-entry errors, reference arrays and the rejected patch. No scientific inputs are published.

## Error summary by unique capture

Flat index is 441 × table + 21 × source + sink, zero based. Combined threshold is 1e-12 times the entry magnitude plus 1e-15 times the maximum reference magnitude in the entire call.

```csv
cell,sha256,entries,max_abs,max_relative,strict_bad_0based,combined_bad_0based
single,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f,441,2.521005654e-11,1.330774721e-10,139 427 428,
single,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c,441,2.280273836e-10,1.186665412e-10,139 427 428,
single,df7ea0fbc4e32fba13c763dd52f6b54e240d37d5deb4063592d86fec45e3c545,441,1.522010962e-09,3.624857796e-10,139 427 428,
batch,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898,2646,3.13775802e-11,3.761293265e-13,,
batch,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751,2646,2.280273836e-10,1.461953032e-13,,
batch,9283e0b2ceba1d00faa096df3b6f8934740757e37454a78a2d224f4f9963f0f1,2646,1.522010962e-09,3.906765247e-13,,
hold260,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b,441,6.061942231e-15,1.888939046e-14,,
hold516,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595,441,5.685500619e-15,2.188849097e-14,,
hold772,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46,441,6.664066685e-15,1.584703201e-14,,
unrelated,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395,441,2.134470438e-11,2.523594422e-13,,
control,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37,441,2.931143759e-18,2.798767588e-14,,
control,c19f243b552cf840c7e3fb5d3c1af89bbd20131d08f33a486dda9fc329958dfe,441,2.396452499e-18,2.118826456e-14,,
control,1359283d18c54e5199bc99b73a4ac59ff0818bb68f958c5b8809fb81242cf32b,441,1.388900819e-17,8.914525003e-14,,
```

## SHA-256 manifest

```text
57fe22c0aad9f6a37ad0eaf6f6416c7e28091ac6e975ff75374a6d2ae144c394  base/src/complex.rs
b50989d5d2f4cfadacd90da5ec978cd300b86565ba0bedb0c4ee978317ff3573  base/bench_openblas
8fc2afdc12fb98a8ad63fb8aaa555672cce82f8ff612dc69328c3e6536cf1334  base/libbismuth.rlib
b2744b854b7edecdf79f972e8468ff35422b5e9665a3bdaa757a6ad12a024e41  base/tests
1250ad5f6e090361285d3e2bc848b3f814886fbbc68455aeff3633cbb1f116ee  trial/src/complex.rs
74eabaf934a523e587eb1b54e73fec19ca8e66923a5476678eab7c00eed24374  trial/bench_openblas
dac39fb5a3275d9097e462e2e77c968743d2c6d323b0da59674c9c695e2c27f1  trial/libbismuth.rlib
d747b6ac354384421b9da91fecc096cdfc3ec606307ebb582d0dbf461df09121  trial/tests
1e7d3534537b8c1b7511f9a70382acfa8120f7c98c12332357fc5cb88ea18855  stream/src/complex.rs
e842c310dc1c94a2354ba2c3cf28d2f191a11a12b243a8784e9b59edfe8de121  stream/bench_openblas
7c05b04b374305f5e5a6f8ef0f390d4a4092c239cb0e7d2644ab92b06f97b882  stream/libbismuth.rlib
235eec240f44d3b455788862548bef90c9d70cd66991f13ad7a3cc34ca0cbb32  stream/tests
e90f968d91c5d15a4993f6068cd0545ee14cd137df7e4059c1a3520bcb33d374  bench_openblas.rs
accd7d8e4e0eeb2b1fb328da17267d157e9cdcaf30f4cccab59d40d58636f439  check_tables.py
43227b820b77297d5ef4b4e5b42ebf4a30582749fff222a62fd6e98a546f91b9  diagnostic.rs
7f40d503b9ce3c0e1ad54554c46895ebe891085046ceeb23aa1ec0a1cf13bb4f  precision.py
132862ccdde6584b5eefb2272443630dc747b01756b6f8ef4458039ce9b97cd5  diagnostic.py
817d5e21de96b385db4eadcb616fb20757abb161c58618c342c706899c8fae17  prepare.py
d095962add66cf306f968ad56e9c0d0f3fb57d4066985234e7b2f784481e080b  run.py
20aabf653c1642a24aa39f7644b1bc4154708197080d6b83d077b4db02b62b03  verify.py
8d5eb2a73da98ca1ba7288d5412bc5c6a5126c8f6b5a266c48a3c6c24c13cf0f  spot.py
bd40ba188297da7a151ac85ef61479b64a49cd588f75272ca071e7d861121c72  structured/s3_nev200/F_b0.bin
9ecfc42989fb7e8c3a0273e7703b3c5b1f0d1a9e9eed71f489cc441a80ef03bd  structured/s3_nev200/F_b1.bin
2017532189e203c5e7a5aebce7867460af56dba4d59b9b00c7c65df90b074e6f  structured/s3_nev200/F_b2.bin
893430552df06683ea65913fd94471d09b57b7557d97e0c918dd9a56a522497b  structured/s3_nev200/F_b3.bin
693a3269a8229964199495feb65d78fccbe5f7ffdadc56dc54f722201fddf383  structured/s3_nev200/F_b4.bin
c708ddd063e2868bd8c201d0680ae2a412d4542f384b29dd591241444b037809  structured/s3_nev200/F_b5.bin
bd40ba188297da7a151ac85ef61479b64a49cd588f75272ca071e7d861121c72  structured/s3_nev200/F_single.bin
3671b9366bf962deae95ce1ee7ae7969ae976a1060f451ac2c98e1f52357ed6a  structured/s3_nev200/R_b0.bin
8f765dea5efe4782ffba52b05900af9dae9fe605765854810089ab26b2975b9b  structured/s3_nev200/R_b1.bin
2ae81cdd4ea2537614717e3f5d4170eb22284e3dad75a26fdac69cb82a38f958  structured/s3_nev200/R_b2.bin
f50c769ec03c979a3282980df443ea9847867a373ead668a29a3a14e8a1e7d4f  structured/s3_nev200/R_b3.bin
b6f43fa7b910dba3e85d95b5abf07d38fb8f1195100b822be04bc813bc9fe781  structured/s3_nev200/R_b4.bin
a62ec8775322e2754c36bc3dbf8ba908328842d832ebb122a08e53c06f18ccc1  structured/s3_nev200/R_b5.bin
3671b9366bf962deae95ce1ee7ae7969ae976a1060f451ac2c98e1f52357ed6a  structured/s3_nev200/R_single.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t16_diag.bin
e0fdd452fce17cc75f46701b26881c74c14c64477dfa382681698cf17589dd4f  structured/s3_nev200/ops_t16_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t19_diag.bin
82e75295968dfcf3b0e62c62e08ca4522900edf987a5d5c43619c6a18c9ddda1  structured/s3_nev200/ops_t19_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t20_diag.bin
a25fce4af585171bcb93139baae13f56716791b6d6b225c6f5af63768cd66f40  structured/s3_nev200/ops_t20_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t21_diag.bin
754c5e2dc264f228c8b704e0ec4796bdb0ee0c834c7a7b57b3eb6e20f8e91961  structured/s3_nev200/ops_t21_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t22_diag.bin
2aa775ea66d41e1a41fba3ddc7880fc5564c17e18b09970dff9f58a11dc25ebf  structured/s3_nev200/ops_t22_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t23_diag.bin
277001415fd05de54f924822eb513adfa435265e1e0cd613dc65d23b49514cce  structured/s3_nev200/ops_t23_h.bin
78b65e27c55024ca2cbbd6b4af33d1cd6496ef97044757fdb9f157bcf9477793  structured/s3_nev200/ops_t24_diag.bin
1951e44be84570c23031798024cbf4d0f68edfc90ffeead3045d34b47c2aefb7  structured/s3_nev200/ops_t24_h.bin
de1357a1edca13c7ea26c2270454f937fd05766b6b62896cf657d02a63657648  hold260/s3_nev65/F_single.bin
db6a7badf4d4e15f6dfd16eeee573a4206d3d90f56ca67e611e61fc05232e2bf  hold260/s3_nev65/R_single.bin
ec44e74c4605366bb9a13892ba52d81c3912e9a57b85462a8d1f1dd1cf7a082a  hold260/s3_nev65/ops_t16_diag.bin
bffcb6c374dfc6a3cb5bcef44ae2733ca76aee44f619d48ecd07ccbfc6db2a6d  hold260/s3_nev65/ops_t16_h.bin
bdf31ad9b94a23550de1c533b2b4541cba05f0ac592125fff4b067e61e9b9b54  hold260/s3_nev65/ops_t24_diag.bin
bfc49e880e5deffbc3b2c1ffff871911d386448ce2ef2e1bb90490d1eb0ee7de  hold260/s3_nev65/ops_t24_h.bin
e839414b9f8413ff443dcc681ed7c19fabf95ca0720a0c548c249dee69bb735e  hold516/s3_nev129/F_single.bin
938d22be907937453c3dad58150cb3ac045e01aad0919196a48aaf734e1de5f6  hold516/s3_nev129/R_single.bin
4406a684113394724115eac362c00a597667629d48f3a97e2ffc2230cf6df45e  hold516/s3_nev129/ops_t16_diag.bin
93f0b44a1f0655cc47433e5252cd2c0380154d334ffebe27812661ec9b706280  hold516/s3_nev129/ops_t16_h.bin
ca1bdc54c7e7b4dac074d15939352fa4757e8b743b1d6f09a87dc4401060eab9  hold516/s3_nev129/ops_t24_diag.bin
bf2fa790c7f6eb904f153fb56e5268cf520da439676083300142eb09e7f72253  hold516/s3_nev129/ops_t24_h.bin
3c8ad5f72439c5b6edaa505345879235e67c86d032c5089e11e8c2024020aa9a  hold772/s3_nev193/F_single.bin
e3895023e44531ca0bcc2d8dd22aa58d48ded75436e6bef6346ad769169433d6  hold772/s3_nev193/R_single.bin
fba64161810e41bde33414937d7bba4afe45b15f90f52f199a3f69c740823b49  hold772/s3_nev193/ops_t16_diag.bin
49a8d9ce029d4c1ac0a6f02a49f9a6f5f31b45ede74dd774f462da8267e203b2  hold772/s3_nev193/ops_t16_h.bin
0aa0218de97215c829c387eb316de139f1a1a293f171648b112b5fb129cbfde7  hold772/s3_nev193/ops_t24_diag.bin
6121be5db7a075af171465ce3ade1974314de9e8a1ffbf1efef964e5f93d6e00  hold772/s3_nev193/ops_t24_h.bin
6eabc3b5e2a9f97151dc98ddef3e4b3f3536a47b1c036dc4dd4032873ff0af9c  inputs/operators/s3_nev200/ops_gA_diag.bin
db8fab034a7dbf4704f9e02e54b5e61d1fa1250c258c9c0774ea4ed42808a3a4  inputs/operators/s3_nev200/ops_gA_h.bin
9f6401f879cbb86ecaaa5d1217433ae5b89b9a665f69490277bb178067f62510  inputs/operators/s3_nev200/ops_gB_diag.bin
dfd58cd18fd3459d8c5534653a31f97bb4136977ce75df5b4dc8e07f5e48af15  inputs/operators/s3_nev200/ops_gB_h.bin
1385eabfde52bf77e61ca9e823278697fe47150a0e4e7951f976d678c6bfaa17  inputs/operators/s3_nev200/F_gen1300.bin
8b573c5846f82eb6a36fea4fa8878d5254c9e39a5ff00f26838d99411073b291  inputs/operators/s3_nev200/R_gen1300.bin
bd40ba188297da7a151ac85ef61479b64a49cd588f75272ca071e7d861121c72  inputs/cpu-v3/bismuth-buw-v3-apcache-trial/trial-data/s3_nev200/F_single.bin
3671b9366bf962deae95ce1ee7ae7969ae976a1060f451ac2c98e1f52357ed6a  inputs/cpu-v3/bismuth-buw-v3-apcache-trial/trial-data/s3_nev200/R_single.bin
d9d2e1f41b85d201e680878599c2172b98e3ae759d2eb0873c4859070f0e5a72  inputs/cpu-v3/bismuth-buw-v3-apcache-trial/trial-data/s3_nev200/ops_t16_diag.bin
93deafe75a22ead30a22f1d004aca992f9dc8cf52c908e428f014ca54709d33f  inputs/cpu-v3/bismuth-buw-v3-apcache-trial/trial-data/s3_nev200/ops_t16_h.bin
d6ebf299c4b7b934cc6a7a159c04dab77023cbbb9fa3bb011a938967b0dd1123  inputs/cpu-v3/bismuth-buw-v3-apcache-trial/trial-data/s3_nev200/ops_t24_diag.bin
3db4df2394e5e3e0f034db24cfcfa88b277b9e0f67ba92ba2f09312eeb7b7dc2  inputs/cpu-v3/bismuth-buw-v3-apcache-trial/trial-data/s3_nev200/ops_t24_h.bin
```

## Raw timings

```csv
series,cell,round,engine,median_ms,timed_samples_ms,peak_MiB,before_MiB,process_s,capture_sha256
screen,single,0,base,340.294,"[307.461,343.459,340.294]",401.6,123.8,2.038457,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,0,trial,321.455,"[321.455,322.541,291.818]",401.7,123.8,1.469435,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,0,ob-outer,230.954,"[230.954,228.409,236.531]",548.6,123.8,1.359878,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
screen,single,0,ob-inner,438.834,"[438.834,765.243,370.104]",539.1,123.8,2.486980,df7ea0fbc4e32fba13c763dd52f6b54e240d37d5deb4063592d86fec45e3c545
screen,single,1,ob-inner,362.513,"[378.066,354.286,362.513]",539.1,123.8,1.880777,df7ea0fbc4e32fba13c763dd52f6b54e240d37d5deb4063592d86fec45e3c545
screen,single,1,ob-outer,233.100,"[229.596,240.469,233.100]",548.6,123.8,1.368761,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
screen,single,1,trial,293.683,"[293.683,289.644,295.630]",401.9,123.8,1.379746,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,1,base,315.423,"[319.155,315.423,304.592]",401.6,123.8,1.572667,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,2,base,316.392,"[315.601,316.392,319.295]",401.7,123.8,1.514517,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,2,trial,288.912,"[287.719,291.400,288.912]",401.9,123.8,1.364391,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,2,ob-outer,229.097,"[226.832,229.097,239.018]",548.5,123.8,1.359375,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
screen,single,2,ob-inner,368.546,"[354.294,368.546,385.606]",539.2,123.8,1.909744,df7ea0fbc4e32fba13c763dd52f6b54e240d37d5deb4063592d86fec45e3c545
screen,single,3,ob-inner,379.549,"[379.549,365.725,384.010]",539.2,123.8,1.991466,df7ea0fbc4e32fba13c763dd52f6b54e240d37d5deb4063592d86fec45e3c545
screen,single,3,ob-outer,237.869,"[231.242,237.869,262.423]",548.5,123.8,1.777227,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
screen,single,3,trial,298.514,"[294.355,298.514,302.714]",401.7,123.7,1.494235,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
screen,single,3,base,320.877,"[320.877,328.148,312.315]",401.8,123.8,1.649726,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
multi,batch,0,base,1902.487,"[1896.465,1908.508]",843.5,565.7,7.489731,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,0,trial,2010.837,"[1845.038,2176.636]",843.6,565.7,7.347443,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,0,ob-outer,1370.783,"[1366.231,1375.334]",990.4,565.7,5.479721,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
multi,batch,0,ob-inner,2151.304,"[2135.426,2167.182]",981.1,565.7,8.404147,9283e0b2ceba1d00faa096df3b6f8934740757e37454a78a2d224f4f9963f0f1
multi,batch,1,ob-inner,2162.131,"[2217.373,2106.889]",981.1,565.7,8.064609,9283e0b2ceba1d00faa096df3b6f8934740757e37454a78a2d224f4f9963f0f1
multi,batch,1,ob-outer,1370.399,"[1373.421,1367.376]",990.3,565.6,5.830714,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
multi,batch,1,trial,2687.729,"[2717.177,2658.281]",843.6,565.7,9.439706,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,1,base,2562.298,"[2406.294,2718.302]",843.7,565.7,8.772836,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,2,base,2704.290,"[2765.139,2643.441]",843.6,565.7,9.297213,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,2,trial,2664.962,"[2658.576,2671.349]",843.7,565.7,9.227107,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,2,ob-outer,2673.642,"[2812.207,2535.076]",990.4,565.7,11.509261,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
multi,batch,2,ob-inner,2510.422,"[2524.702,2496.143]",980.9,565.6,9.601629,9283e0b2ceba1d00faa096df3b6f8934740757e37454a78a2d224f4f9963f0f1
multi,batch,3,ob-inner,5111.032,"[4631.278,5590.786]",981.1,565.7,14.046849,9283e0b2ceba1d00faa096df3b6f8934740757e37454a78a2d224f4f9963f0f1
multi,batch,3,ob-outer,1415.706,"[1423.181,1408.231]",990.5,565.7,6.518883,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
multi,batch,3,trial,1828.748,"[1793.531,1863.965]",843.7,565.7,6.478235,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
multi,batch,3,base,1881.924,"[1901.296,1862.552]",843.6,565.6,6.661410,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,single,0,base,474.233,"[489.089,471.151,474.233]",401.9,123.8,3.722467,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,0,stream,458.379,"[440.604,500.847,458.379]",265.8,123.7,2.266604,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,1,stream,510.089,"[510.089,550.177,468.666]",266.0,123.7,2.498248,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,1,base,566.674,"[566.674,675.054,478.630]",401.8,123.7,2.884878,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,2,base,588.330,"[593.635,588.330,543.330]",401.8,123.7,2.791741,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,2,stream,520.051,"[515.564,520.051,569.807]",266.1,123.8,2.555862,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,3,stream,488.944,"[470.447,488.944,493.734]",265.7,123.7,2.165064,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,single,3,base,521.828,"[521.828,565.486,430.333]",401.9,123.8,2.739253,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
flow,batch,0,base,2636.320,"[3102.667,2636.320,2632.098]",844.1,565.7,14.533848,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,0,stream,2857.475,"[2734.857,2857.475,2899.762]",707.6,565.7,13.228583,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,1,stream,2569.089,"[2569.089,2378.122,2697.340]",707.8,565.7,12.125719,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,1,base,3065.804,"[3116.424,3065.804,2810.947]",843.8,565.7,13.701522,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,2,base,2265.624,"[2265.624,2026.974,2703.311]",843.7,565.6,11.456272,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,2,stream,1800.682,"[2050.700,1800.682,1731.639]",707.7,565.7,8.588473,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,3,stream,1732.646,"[1733.848,1732.646,1710.804]",707.7,565.7,8.011110,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
flow,batch,3,base,2304.822,"[2304.822,2555.606,2020.904]",843.4,565.6,10.121763,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
clean,single,0,base,312.211,"[315.004,309.190,312.211]",401.5,123.8,1.992371,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,0,stream,296.435,"[292.092,296.435,298.025]",265.7,123.8,1.383845,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,1,stream,307.666,"[333.243,307.666,289.465]",265.9,123.8,1.414041,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,1,base,320.888,"[339.009,320.888,318.108]",401.7,123.8,1.560639,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,2,base,321.971,"[317.304,338.133,321.971]",401.7,123.7,1.535740,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,2,stream,297.377,"[298.514,296.144,297.377]",265.8,123.8,1.478188,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,3,stream,309.927,"[310.662,309.927,288.168]",265.7,123.7,1.467440,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
clean,single,3,base,314.895,"[313.847,314.895,317.389]",401.6,123.7,1.602776,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
batchAB,batch,0,base,1878.761,"[1871.781,1885.741]",843.5,565.6,7.720748,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,0,stream,1814.302,"[1859.215,1769.388]",707.7,565.6,6.826945,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,1,stream,1717.581,"[1712.947,1722.214]",707.7,565.7,6.201714,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,1,base,2299.693,"[2237.775,2361.610]",843.6,565.7,7.612385,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,2,base,1926.154,"[1953.389,1898.919]",843.6,565.7,7.080120,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,2,stream,1738.714,"[1742.908,1734.519]",707.7,565.7,6.448084,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,3,stream,1733.255,"[1753.219,1713.292]",707.7,565.6,6.195880,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
batchAB,batch,3,base,1888.398,"[1925.883,1850.913]",843.6,565.7,6.744533,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
hold,hold260,0,base,13.103,"[13.103,11.346,17.381]",49.6,18.1,0.089807,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
hold,hold260,0,stream,18.244,"[44.179,13.677,18.244]",41.5,18.1,0.113631,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
hold,hold260,1,stream,10.316,"[10.316,10.129,11.261]",41.4,18.1,0.065234,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
hold,hold260,1,base,12.098,"[12.264,12.098,12.086]",49.5,18.1,0.072876,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
hold,hold516,0,base,68.163,"[68.163,68.655,67.119]",183.2,66.6,0.398186,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
hold,hold516,0,stream,64.318,"[64.318,61.756,66.104]",167.2,66.6,0.341231,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
hold,hold516,1,stream,66.306,"[70.436,66.306,65.766]",167.1,66.6,0.350635,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
hold,hold516,1,base,67.310,"[67.310,67.949,66.193]",183.4,66.7,0.352083,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
hold,hold772,0,base,157.052,"[157.052,161.023,154.997]",405.3,147.2,0.907770,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
hold,hold772,0,stream,130.823,"[171.364,129.277,130.823]",278.0,147.2,0.741380,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
hold,hold772,1,stream,131.274,"[131.274,134.833,127.254]",278.1,147.2,0.671764,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
hold,hold772,1,base,156.105,"[156.105,164.605,155.593]",405.3,147.2,1.047255,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
hold,unrelated,0,base,339.038,"[339.038,342.696,336.294]",401.6,123.7,1.599926,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
hold,unrelated,0,stream,332.584,"[330.050,335.592,332.584]",401.6,123.8,1.666980,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
hold,unrelated,1,stream,353.385,"[353.385,358.919,329.741]",401.5,123.8,1.599971,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
hold,unrelated,1,base,348.269,"[345.946,348.269,359.280]",401.4,123.8,1.623544,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
controls,control,0,base,1452.063,"[1536.083,1368.043]",1051.5,324.2,5.594020,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
controls,control,0,stream,1015.277,"[1016.128,1014.426]",1051.6,324.1,3.883539,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
controls,control,0,ob-outer,1405.914,"[1469.076,1342.753]",1429.3,324.1,5.713502,c19f243b552cf840c7e3fb5d3c1af89bbd20131d08f33a486dda9fc329958dfe
controls,control,0,ob-inner,2677.201,"[1318.223,4036.178]",1413.4,324.1,8.346015,1359283d18c54e5199bc99b73a4ac59ff0818bb68f958c5b8809fb81242cf32b
controls,control,1,ob-inner,1341.358,"[1312.805,1369.910]",1413.2,324.2,6.965399,1359283d18c54e5199bc99b73a4ac59ff0818bb68f958c5b8809fb81242cf32b
controls,control,1,ob-outer,946.268,"[960.227,932.310]",1429.5,324.2,4.576449,c19f243b552cf840c7e3fb5d3c1af89bbd20131d08f33a486dda9fc329958dfe
controls,control,1,stream,1052.467,"[1063.798,1041.136]",1051.5,324.1,3.961894,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
controls,control,1,base,991.719,"[994.590,988.848]",1051.4,324.1,3.752679,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
repeat,hold260,0,base,11.682,"[12.988,11.507,24.378,11.682,11.642]",49.4,18.1,0.157849,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,0,stream,11.939,"[11.939,14.405,11.821,12.496,10.930]",41.6,18.1,0.134920,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,1,stream,10.420,"[10.420,10.232,10.211,12.748,11.266]",41.3,18.1,0.092733,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,1,base,11.287,"[11.092,11.287,12.518,13.252,10.410]",49.5,18.1,0.135523,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,2,base,12.815,"[13.148,11.211,10.625,13.902,12.815]",49.5,18.1,0.118894,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,2,stream,11.197,"[10.534,11.235,10.355,11.197,13.274]",41.2,18.1,0.106874,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,3,stream,10.907,"[10.907,11.958,10.869,11.018,10.355]",41.3,18.1,0.095089,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,3,base,24.003,"[18.033,14.587,24.003,53.479,36.945]",49.5,18.1,0.217036,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,4,base,12.259,"[15.923,12.259,13.860,11.528,10.803]",49.7,18.1,0.151053,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,4,stream,10.966,"[10.626,15.965,12.097,10.590,10.966]",41.3,18.1,0.138342,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,5,stream,13.125,"[12.886,13.453,13.415,12.545,13.125]",41.4,18.1,0.103246,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold260,5,base,10.834,"[12.391,11.201,10.240,10.515,10.834]",49.7,18.1,0.107011,04390a228d88129b8ce6e6d23bbb024f898e0012531a2a0ba705ecd028c57f1b
repeat,hold516,0,base,74.668,"[86.739,97.314,74.668,67.225,69.173]",183.4,66.6,0.735003,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,0,stream,64.721,"[65.178,64.339,64.077,66.987,64.721]",166.9,66.6,0.487158,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,1,stream,67.553,"[67.553,67.766,66.921,66.783,67.994]",167.0,66.6,0.491298,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,1,base,68.127,"[66.404,66.652,68.127,77.542,69.816]",183.5,66.6,0.518110,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,2,base,71.184,"[69.097,148.004,75.114,71.184,70.820]",183.2,66.7,0.645373,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,2,stream,64.574,"[60.643,64.574,64.778,64.362,65.415]",167.0,66.6,0.483064,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,3,stream,65.177,"[62.459,67.117,66.848,65.177,62.644]",167.0,66.6,0.503966,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,3,base,70.831,"[71.548,71.610,70.831,70.829,64.713]",183.3,66.6,0.558264,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,4,base,67.034,"[62.387,68.312,75.323,66.889,67.034]",183.4,66.7,0.492682,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,4,stream,66.318,"[65.239,66.318,70.116,72.040,66.104]",167.2,66.6,0.489693,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,5,stream,68.933,"[68.933,81.262,69.763,64.069,61.790]",167.1,66.6,0.519345,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold516,5,base,66.760,"[66.760,66.325,68.189,64.507,67.756]",183.4,66.6,0.565542,0456af5f38de8c4d3c150bcab847706746800b07ca175de8009d8ef7e4e31595
repeat,hold772,0,base,152.141,"[162.985,152.141,150.886,154.133,150.955]",405.3,147.2,2.124603,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,0,stream,131.156,"[128.424,128.716,137.074,131.156,140.082]",277.8,147.1,0.954528,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,1,stream,136.142,"[136.142,135.533,133.799,149.108,138.930]",278.1,147.2,1.087461,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,1,base,166.945,"[158.085,156.294,166.945,195.003,177.682]",405.4,147.2,1.300159,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,2,base,154.387,"[153.970,154.387,158.206,152.555,155.454]",405.2,147.2,1.141636,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,2,stream,144.375,"[136.881,171.567,143.714,155.805,144.375]",278.0,147.2,1.059308,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,3,stream,138.216,"[138.216,141.711,135.491,135.132,210.710]",278.3,147.2,1.068859,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,3,base,163.133,"[158.733,168.443,169.199,163.133,158.783]",405.2,147.2,1.263409,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,4,base,158.953,"[158.953,163.416,156.736,156.654,159.179]",405.3,147.2,1.190845,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,4,stream,138.939,"[155.774,132.927,130.227,138.939,140.262]",278.0,147.2,0.993298,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,5,stream,130.254,"[129.492,136.814,131.916,129.617,130.254]",278.0,147.1,0.955783,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
repeat,hold772,5,base,160.757,"[164.709,160.757,159.370,164.114,156.142]",405.3,147.2,1.341113,5ef766a3f9bffa98497900faffd546eab4b6b37a5d40663e9cf2a1fcba35ef46
vendor,single,0,stream,293.615,"[293.615,345.702,292.108]",265.7,123.7,1.495426,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
vendor,single,0,ob-outer,227.715,"[225.936,241.222,227.715]",548.6,123.8,2.015378,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
vendor,single,1,ob-outer,228.020,"[235.448,228.020,221.235]",548.6,123.8,1.320271,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
vendor,single,1,stream,298.629,"[309.952,282.190,298.629]",265.9,123.8,1.402039,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
vendor,single,2,stream,298.797,"[357.082,298.797,295.044]",265.8,123.8,1.463651,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
vendor,single,2,ob-outer,228.763,"[235.797,228.763,226.371]",548.6,123.8,2.112010,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
vendor,single,3,ob-outer,228.948,"[224.119,228.948,233.020]",548.5,123.8,1.403651,1790c62e80a371e7295c9569a32dfb6cd1eec03221a0ff1f7f44457d0f809d8c
vendor,single,3,stream,282.610,"[276.629,282.610,302.789]",265.8,123.8,1.443994,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
vendor,batch,0,stream,1682.961,"[1678.491,1699.525,1682.961]",707.7,565.6,9.008998,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
vendor,batch,0,ob-outer,1379.533,"[1367.021,1379.533,1432.951]",990.3,565.7,6.856039,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
vendor,batch,1,ob-outer,1358.857,"[1329.954,1358.857,1376.055]",990.5,565.7,6.696240,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
vendor,batch,1,stream,1695.553,"[1695.553,1701.803,1669.307]",707.6,565.7,8.375925,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
vendor,batch,2,stream,1773.238,"[1800.830,1773.238,1751.131]",707.8,565.6,8.406378,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
vendor,batch,2,ob-outer,1424.727,"[1442.578,1424.727,1411.054]",990.5,565.7,7.046206,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
vendor,batch,3,ob-outer,1390.974,"[1390.974,1459.885,1367.960]",990.5,565.7,6.802162,a2401956844f44fa9a68e4411942215310ed2d92eae8abb9c20f858012335751
vendor,batch,3,stream,1663.478,"[1671.644,1663.478,1654.098]",707.6,565.6,7.983102,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
boundary,control,0,stream,1011.648,"[1011.648,1018.486,1004.482]",1051.4,324.1,4.976294,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,0,base,1247.574,"[1315.312,1247.574,1036.525]",1051.3,324.1,5.339010,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,1,base,1238.583,"[1163.527,1238.583,1367.945]",1051.4,324.1,5.990403,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,1,stream,993.137,"[993.137,1030.202,982.888]",1051.5,324.2,5.056888,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,2,stream,1027.093,"[1069.651,1027.093,988.745]",1051.5,324.1,4.778319,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,2,base,984.422,"[984.422,956.523,1003.079]",1051.5,324.2,4.724967,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,3,base,989.924,"[1089.493,956.154,989.924]",1051.4,324.2,4.640663,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,control,3,stream,983.105,"[981.065,990.223,983.105]",1051.7,324.1,4.621450,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
boundary,unrelated,0,stream,333.246,"[333.246,328.655,335.248]",401.6,123.8,1.657451,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,0,base,353.037,"[353.037,393.651,326.696]",401.6,123.8,1.618970,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,1,base,324.605,"[324.605,319.765,331.169]",401.4,123.7,1.624115,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,1,stream,429.208,"[336.867,429.208,452.227]",401.7,123.8,1.766363,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,2,stream,328.148,"[333.906,321.316,328.148]",401.7,123.8,1.779138,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,2,base,445.654,"[344.032,445.654,497.796]",401.6,123.8,1.899024,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,3,base,348.707,"[335.706,348.707,351.966]",401.8,123.8,1.670762,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
boundary,unrelated,3,stream,333.729,"[333.729,386.308,325.472]",401.8,123.7,1.604021,20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395
```
