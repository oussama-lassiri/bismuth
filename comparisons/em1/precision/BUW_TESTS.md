# CPU pilot v4 verification, 15 December 2026

[Run notes](BUW.md) · [offline extension](buw.py) · [reviewer](review.py)

**Current v4 package.** See the [reviewer update and replacement hashes](../STORED_20261215.md#private-cpu-pilot-v4-update).
The distributed archive SHA-256 is now 4b0281bbacf2ffadde823a282fed98d7c6cacf637ae43f5cab4bde7ac034537c.
All hashes below refer to the first validation. The drivers and numerical
sources are unchanged. Recheck a four-worker quick OpenBLAS smoke with
`python3 test_review.py smoke/return` beside the current review.py.

Private distribution. No original matrix blocks, vendor libraries or executables in
the kit. The revision is fixed at #13 e65410f7961260b261f4708f6e236c45857116c5
and #14 a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a. All comparisons below
use a generated n=160 smoke table on a shared Xeon Platinum 8573C VM.
No BUW run, no i9 gate and no claim about the original Em1 case.

## Build and verification

* BUW.md at f4707a1ed8cbd91c5548dd8e9fbd7ca1dbce038c
* review.py at 524070e647dbb27176f440a626a3c05d0f9cd38d
* buw.py at fc76d8b8037ff81711553b09ea643d222a1e820f
* Bismuth-BUW-Em1-CPU-v4.zip (939132 bytes) SHA-256
  034e27d5145fff438849e61935d35fd56a86f064af2b52a4605823b8ea864b9c.
  Extracted again, checked 130 checksums and Bash and Python syntax.
* Bismuth-BUW-CPU-v4-local-evidence.zip SHA-256
  fcd8f31a01c8ed3bb1d471ff5b5fdb7a1f37f1acf046534502d570cc20ab1edc
  retains process logs, captures, telemetry and per-entry errors privately.
* Build with Rust 1.100.1 (20ddd01716a87c0fcf06ae4752d85a4abc15bcdf,
  LLVM 23.1.5), edition 2021, -O -C codegen-units=1 -C llvm-args=-align-all-functions=6.
  The bench_openblas drivers add -C target-feature=+avx2,+fma.
  The second ABI reused the six rlibs. NumPy 2.3.5.
* kitnative uses standard LP64 symbols, CasADi OpenBLAS 0.3.24 CORE2
  71fd78873ef428af8c1e5aac416f62dc6740258f308267d108384a953d5104b2.
  kitlocal uses --scipy-lp64, OpenBLAS 0.3.30 SkylakeX
  8fb864c29cac4b25f6e2c139491ea96f2724dde42d51394f84e9c4a622e34790.
  Their different kernels make the older build a poor proxy for the fastest rival.

```text
kitnative manifest 918acda068c3e7e376c2d13d0ac1c6b60cfc9ea14a2c8d9745eb16151f7b8400
bfaefa53cdb6b048fee839d96b7db76989e1864c27a10045ae72adc2e79d45fa  build/candidate/bench_openblas
568b1f7595adc4dc728049b248c4c1f7f573efb42c110535ccaaf9ce74816ace  build/previous/bench_openblas
80ac28ba10be8c881708006818be6d694423f18f123c5f01002ceb55b59f4e91  build/prior/bench_openblas
ec679c7a5a04a588dcf4d5fbb841be52871a70570f5ce3e215591fdaecfef0e9  build/profile/bench_openblas
13e63f073d98db235d72e9f7a07c0ce6051e469bc24d735e28abf8360ee79866  build/related/bench_openblas
c0c0ec4ef7cc860496a8289957ffd36bbc8ea4a163a2454f9069a309d2c53d61  build/stream/bench_openblas
kitlocal manifest 828907172758197723522cbc0bf802ddce4d0d95e6e507ea50e3106f80a8493f
a147d73cd07e6c9f664e0e75738a2a13cf6ede2f83a14f554c76220431c900ec  build/candidate/bench_openblas
1d365af5a3d5f573693f86e39d03273abce32a44e2ea0263459dec0c7e0e10d3  build/previous/bench_openblas
8092a4f500b7f04d2e25226bf858e94bf5cfb3cc2c5a8f2ead1e3559182ef29b  build/prior/bench_openblas
33768e2fe397c0d11c845f60d8253ee9f1436d8dcd0dbd8fcca403c2334cbe47  build/profile/bench_openblas
da5731838027c5e44d8563d1c45d795ccba7c446a427e42572b609379f216340  build/related/bench_openblas
f3c181bb16ae35e5827570cf161a87ccffcebe0e55c2a2e87741faecbf751549  build/stream/bench_openblas
```

## Results

All 160 fresh timed processes passed the strict 1e-12 relative check on all
441 entries against extended precision. #13 and #14 matched bit for bit.
Six separate instrumented profiles are outside timing. The reviewer and
installer together rejected 12 negative cases, including copied runs,
missing rows, changed errors, missing telemetry and swapped revisions.
The initial multi-worker attempt lacked sibling topology. Only quick
generated smoke can proceed on multiple pinned logical CPUs in that case.

For each ABI, smoke uses CPUs 1–4, two opposing orders, one warm and one
timed call. Full and second are independent sessions on CPU 2 with four
rotated/reversed orders, one warm and five timed calls per process.
The fastest correct SciPy schedule took 10.042 and 9.8275 ms in those two
sessions versus 38.404 and 33.4125 ms for #14. At this width #14 does
not use compact projection. Test the dispatch separately. These times
are diagnostic. Thermal counters unavailable, no acceptance verdict.
The historical candidate label refers to pilot 3.1. The compensated
implementation is an opt-in comparison. RSS is process high water.

```csv
variant,series,engine,median_ms,peak_mib,max_rel,raw_process_medians_ms
kitnative,smoke,candidate,12.538499999999999,21.1,5.3549061178807676e-14,11.308 13.769
kitnative,smoke,compensated,62.3925,13.7,1.0974695265091839e-16,58.318 66.467
kitnative,smoke,ob-inner,20.195999999999998,26.0,1.2754891072733322e-13,20.182 20.21
kitnative,smoke,ob-outer,12.372499999999999,26.2,1.2410552784019906e-13,12.674 12.071
kitnative,smoke,previous,346.5615,20.5,5.3549061178807676e-14,346.265 346.858
kitnative,smoke,prior,59.454499999999996,20.5,5.3549061178807676e-14,57.252 61.657
kitnative,smoke,related,9.911999999999999,21.1,5.3549061178807676e-14,9.862 9.962
kitnative,smoke,stream,9.527999999999999,21.0,5.3549061178807676e-14,9.901 9.155
kitnative,full,candidate,38.92,26.7,5.3549061178807676e-14,39.951 37.334 46.218 37.889
kitnative,full,compensated,132.6255,9.7,1.0974695265091839e-16,131.603 130.617 133.648 134.151
kitnative,full,ob-inner,35.480500000000006,25.7,1.2754891072733322e-13,35.17 35.645 36.336 35.316
kitnative,full,ob-outer,34.833,25.7,1.2410552784019906e-13,34.892 34.038 34.774 36.092
kitnative,full,previous,350.33050000000003,26.7,5.3549061178807676e-14,351.137 348.548 354.738 349.524
kitnative,full,prior,192.74599999999998,26.7,5.3549061178807676e-14,188.593 195.565 189.927 200.513
kitnative,full,related,33.806,26.7,5.3549061178807676e-14,33.673 34.425 33.659 33.939
kitnative,full,stream,33.68,26.7,5.3549061178807676e-14,32.525 32.9 35.327 34.46
kitnative,second,candidate,39.452,26.7,5.3549061178807676e-14,38.851 39.792 39.112 46.127
kitnative,second,compensated,134.5115,9.7,1.0974695265091839e-16,133.041 135.982 132.239 149.718
kitnative,second,ob-inner,35.579,25.6,1.2754891072733322e-13,35.089 36.069 35.062 36.908
kitnative,second,ob-outer,35.60850000000001,25.8,1.2410552784019906e-13,36.249 36.212 35.005 33.871
kitnative,second,previous,364.798,26.6,5.3549061178807676e-14,365.618 363.978 358.083 376.83
kitnative,second,prior,192.598,26.7,5.3549061178807676e-14,193.964 191.232 190.653 197.581
kitnative,second,related,33.683,26.7,5.3549061178807676e-14,33.27 33.766 33.6 34.108
kitnative,second,stream,33.5985,26.7,5.3549061178807676e-14,34.379 32.725 35.254 32.818
kitlocal,smoke,candidate,11.218,21.0,5.3549061178807676e-14,11.513 10.923
kitlocal,smoke,compensated,64.6135,13.7,1.0974695265091839e-16,67.059 62.168
kitlocal,smoke,ob-inner,19.804000000000002,26.4,7.134059321968914e-14,29.038 10.57
kitlocal,smoke,ob-outer,4.697,26.4,6.878821051691421e-14,4.337 5.057
kitlocal,smoke,previous,356.3805,20.5,5.3549061178807676e-14,348.796 363.965
kitlocal,smoke,prior,60.659,20.7,5.3549061178807676e-14,59.772 61.546
kitlocal,smoke,related,10.549,20.9,5.3549061178807676e-14,11.553 9.545
kitlocal,smoke,stream,10.1795,21.1,5.3549061178807676e-14,11.188 9.171
kitlocal,full,candidate,39.2875,26.7,5.3549061178807676e-14,63.547 38.607 38.353 39.968
kitlocal,full,compensated,137.3255,9.7,1.0974695265091839e-16,132.728 139.333 141.361 135.318
kitlocal,full,ob-inner,10.413,26.1,7.134059321968914e-14,10.48 10.587 10.346 9.819
kitlocal,full,ob-outer,10.042,26.2,6.878821051691421e-14,9.715 9.359 10.369 10.538
kitlocal,full,previous,356.6935,26.7,5.3549061178807676e-14,352.6 353.779 379.235 359.608
kitlocal,full,prior,191.58350000000002,26.7,5.3549061178807676e-14,187.449 190.941 192.226 200.557
kitlocal,full,related,33.418,26.6,5.3549061178807676e-14,32.897 33.176 35.296 33.66
kitlocal,full,stream,38.403999999999996,26.7,5.3549061178807676e-14,32.265 48.903 38.773 38.035
kitlocal,second,candidate,38.6495,26.7,5.3549061178807676e-14,37.914 40.57 38.314 38.985
kitlocal,second,compensated,135.843,9.6,1.0974695265091839e-16,138.469 134.528 136.938 134.748
kitlocal,second,ob-inner,9.8275,26.1,7.134059321968914e-14,9.686 10.82 9.969 9.17
kitlocal,second,ob-outer,10.186,26.2,6.878821051691421e-14,10.043 10.776 10.329 9.774
kitlocal,second,previous,351.7805,26.6,5.3549061178807676e-14,353.41 364.786 350.086 350.151
kitlocal,second,prior,189.808,26.7,5.3549061178807676e-14,191.245 210.77 188.371 186.616
kitlocal,second,related,34.9995,26.7,5.3549061178807676e-14,34.676 37.905 33.649 35.323
kitlocal,second,stream,33.4125,26.7,5.3549061178807676e-14,34.253 40.714 32.434 32.572
```
