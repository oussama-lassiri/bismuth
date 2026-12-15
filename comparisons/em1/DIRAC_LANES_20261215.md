# Four-source AVX2 Dirac exploration, 15 December 2026

Use the [#8 solver](https://github.com/oussama-lassiri/bismuth/pull/8) at
`16dfac88779ddaff8024406a147e4074d10f5f02` for the next experiment.
The rebuilt parent rlib and matched executable reproduce both stored SHA-256
values. Only the local four-source hopping kernel changed in each timed trial.
The extra preflight in the repository benchmark driver is a separate comparison
change. The matched timing harness was identical for every binary.

**Do not promote the arithmetic change.** The first build won eight pairs.
Integrating the same arithmetic under the existing public name and moving
the former kernel to test-only use failed to repeat the gain. This is a
shared host with no thermal or clock counters. Load averages, setup and
process times belong with the raw observations. The change in timing does
not isolate code layout, frequency or neighboring work as its cause.

## Method and results

The four RHS representation places four real lanes next to four imaginary
lanes. A single AVX2 register can hold both. Swap 128-bit halves and flip
the low sign bits for multiplication by i. Broadcast each complex coefficient
once per colour and preserve the separate multiply and five FMA steps per
component. Both trials use the same validated AVX2 and FMA path, with no
change to the Krylov reductions, tolerance or iteration cap.

Each pair launched new processes on CPUs 1–4 with reversed order in alternate
rounds. The four open-boundary prototype pairs are two consecutive AB/BA
series separated by the two-source control. The fields are generated
48 × 24³ inputs. The per case uses the periodic gauge and antiperiodic
fermion boundary. The opn case uses the open field. Use the same stored RHS
bytes checked against the generated basis for the first two or four columns
at t=16, n_ev=200, charm m0=0.15. All processes checked the full residual
against 1e-10. Setup includes field loading. The solve and process times
have different scopes.

| Trial | BC | RHS | Parent median ms | Trial median ms | Median time saved | Mean time saved | Faster pairs | Worst true residual |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| spin | opn | 4 | 18575.75 | 17602.45 | +5.24% | +6.18% | 4/4 | 1.755e-11 |
| spin | opn | 2 | 12923.55 | 12445.85 | +3.70% | +3.70% | 2/2 | 1.69e-11 |
| spin | per | 4 | 18883.80 | 17966.10 | +4.86% | +4.86% | 2/2 | 1.801e-11 |
| packed | opn | 4 | 19390.00 | 20358.70 | -5.00% | -5.00% | 0/2 | 1.74e-11 |
| packed | opn | 2 | 13188.65 | 15623.50 | -18.46% | -18.46% | 0/2 | 1.702e-11 |
| packed | per | 4 | 19672.90 | 17971.45 | +8.65% | +8.65% | 2/2 | 1.941e-11 |

The historical four-source openQCD 2.4.3 DFL timer of 4.23 seconds per
source still requires a matched rerun, including setup and reuse. Its 113 s
process duration included solves and exports. The original host executable
and matched openQCD binary are absent. Do not rank the timings across
allocations. No claim for 8/16 RHS, full configurations, another processor,
GPU, a real ensemble or Em1.

## Reproduction

Rust 1.100.1, Linux x86-64 Xeon Platinum 8573C. Use an isolated copy of
the source for each patch below. For nrhs=2 or 4 use a separate working
directory with the corresponding verified rhs.bin. The existing recovered
matched-sap.rs driver checks it before solving. Each timed cell used

```sh
rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 --crate-type rlib --crate-name bismuth src/lib.rs -o libbismuth.rlib
rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 --extern bismuth=libbismuth.rlib matched-sap.rs -o bench_openblas
taskset -c 1-4 ./bench_openblas matched --bc "$bc" --quark charm --nrhs "$nrhs" --nev 200 --tsrc 16 --cnfg "$fields"
```

### Correctness and code generation

Both experimental builds passed 61 release unit tests, seven Dirac tests,
six solver tests and four cancellation tests. The parent and both trials
also passed [the separate AVX2/FMA probe](w4_reference.rs) on three other
lattices with open and antiperiodic boundaries, two masses, and one to four
active sources. Each build passed 120 scalar double-precision comparisons
with maximum relative L2 error 1.019e-7 (limit 2e-6). The odd-site workspace
and output matched the eight-lane single-precision path bit for bit, including
the inactive lanes. All 28 solves took 52 iterations and 3 restarts.

The four-lane hopping function went from 267 to 178 static instructions
in the local disassembly, with no stack vector spills found by a local
scan. Both experimental functions have identical instruction listings after
normalizing addresses. This is insufficient to predict runtime.
[Draft #15](https://github.com/oussama-lassiri/bismuth/pull/15) at
`385fd9554f08da65f280c51ad10862b94e319c5e` exercises both widths before
benchmark timing. The extracted preflight ran on the parent and both trials.
The full edited driver passed metadata compilation with the parent library
and the bench feature. The original linked benchmark and hardware gate remain
pending. Next separate setup from amortized multi-source solves and test
a deflated solver against the same individual residuals.

## Input and build hashes

```text
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  field/firstspin
f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5  rhs/firstspin
4e81eadc88625144613394f98448375f676af2dbf85937850cf07b05c199ce8a  runner
7e00c43489fc95ef09d94b315bccecd9c689c6e3690a023cd08dcf656da41594  spinbase/bench_openblas
58390ef223a81c37db46750d6105fdef4c0463003dd6271065cb9b4a5c859dda  spinbase/libbismuth.rlib
dced511c48d1cc1f807ab9ad1e5766f38e9ad2fa6c46f6a475dc141809b81190  spin/bench_openblas
77a42e9cfeca7c018a13ff6884fe84ebb48c3c81547346f9fb969f67451fab9c  spin/libbismuth.rlib
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  field/nextspin
f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5  rhs/nextspin
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  field/twospin
22287755e867b4bd9aa8f8f704446c6f847b362dc34bba277bb11b94d0911709  rhs/twospin
1a0286f297d18a2c30444d75b31296c5f7f8b7a6c05f8fe5bf239c061ef8cb84  field/persp
f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5  rhs/persp
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  field/pack4
f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5  rhs/pack4
a4fbe92501f2021e67a7225d4973c33d3ffdf6eaa4f2ffb4eb6d8e58a00afe0f  packed/bench_openblas
46bc21436c16e500f0b05b56009800c6ea82f5764946f1b6c68196cc8c2e5a89  packed/libbismuth.rlib
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  field/pack2
22287755e867b4bd9aa8f8f704446c6f847b362dc34bba277bb11b94d0911709  rhs/pack2
1a0286f297d18a2c30444d75b31296c5f7f8b7a6c05f8fe5bf239c061ef8cb84  field/packp
f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5  rhs/packp
4a66e4d3e9cda9f8c032770cdb3413c74bb8d33351446209185ac3bec2036403  pr4-w4/src/dirac/mrhs.rs
6a72f2c098a9b0fdefecdd804b090f4cead2907a24d1e6743201be6cf60ab04a  spin/src/dirac/mrhs.rs
59ee17311a26216a703b506f2ddb7c49efc2903c3c334144bb0f995f4000b691  packed/src/dirac/mrhs.rs
b5318f85286203b83db01cafac4276d39ed4d1340909743949a5f27a36000448  packed/src/bin/bench_openblas.rs
65e0c0d80bd57ec3f93d860cfeb201a5802274e93bacaa89307f2f55f9b6f402  spin/tests
86300344e4a4693d14e33692c75702563e4c5a743f05a41bee4ee84b82d1a0bf  packed/tests
058e1519db2089378bbe2bf8667ec63af609e2f364f86aa6109ba85363329d0b  w4_reference.rs
```

## Process records

The raw wall column is in seconds. Before and after contain the one, five
and fifteen minute host load averages. No slow sample has been dropped.

```csv
series,round,tag,bc,rhs,wall,before,after,load_ms,setup_ms,solve_ms,ms_per_rhs,independent_res,iters,restarts,threads,peak_mib
firstspin,0,spinbase,opn,4,27.78114613400021,"[1.76904296875, 3.24658203125, 2.6513671875]","[1.9306640625, 3.1630859375, 2.638671875]",2167.0,7737.0,18138.2,4534.54,1.669e-11,52.0,3.0,4.0,5031.7
firstspin,0,spin,opn,4,26.69367233899993,"[1.9306640625, 3.1630859375, 2.638671875]","[1.75, 3.00244140625, 2.60205078125]",2077.0,7214.6,17498.8,4374.7,1.652e-11,52.0,3.0,4.0,5031.7
firstspin,1,spin,opn,4,26.758349946999715,"[1.75, 3.00244140625, 2.60205078125]","[2.0537109375, 2.970703125, 2.60205078125]",1933.0,7186.1,17649.1,4412.27,1.488e-11,52.0,3.0,4.0,5031.8
firstspin,1,spinbase,opn,4,29.14861732600002,"[2.0537109375, 2.970703125, 2.60205078125]","[2.02880859375, 2.87744140625, 2.58251953125]",2000.0,7191.2,19947.0,4986.75,1.63e-11,52.0,3.0,4.0,5031.5
nextspin,0,spinbase,opn,4,29.39528002299994,"[1.8359375, 2.603515625, 2.51123046875]","[1.966796875, 2.56103515625, 2.5]",1955.0,8516.4,18953.8,4738.44,1.719e-11,52.0,3.0,4.0,5031.6
nextspin,0,spin,opn,4,27.513610479999898,"[1.966796875, 2.56103515625, 2.5]","[2.23828125, 2.580078125, 2.50830078125]",2238.0,7564.7,17879.8,4469.95,1.755e-11,52.0,3.0,4.0,5031.7
nextspin,1,spin,opn,4,26.703349760000037,"[2.23828125, 2.580078125, 2.50830078125]","[2.29443359375, 2.55810546875, 2.5029296875]",1981.0,6949.0,17555.8,4388.95,1.717e-11,52.0,3.0,4.0,5031.6
nextspin,1,spinbase,opn,4,28.004947938999976,"[2.29443359375, 2.55810546875, 2.5029296875]","[2.27685546875, 2.52978515625, 2.49462890625]",2265.0,7726.8,18197.7,4549.43,1.606e-11,52.0,3.0,4.0,5031.7
twospin,0,spinbase,opn,2,22.256557848000284,"[1.8662109375, 2.82958984375, 2.568359375]","[1.85888671875, 2.74658203125, 2.54638671875]",2019.0,7927.3,13144.6,6572.3,1.69e-11,52.0,3.0,4.0,4178.6
twospin,0,spin,opn,2,19.88171774700004,"[1.85888671875, 2.74658203125, 2.54638671875]","[2.03955078125, 2.73046875, 2.544921875]",1914.0,6633.4,12260.4,6130.22,1.68e-11,52.0,3.0,4.0,4178.7
twospin,1,spin,opn,2,21.064264403999914,"[2.03955078125, 2.73046875, 2.544921875]","[2.1689453125, 2.7158203125, 2.54443359375]",2159.0,7241.5,12631.3,6315.67,1.624e-11,52.0,3.0,4.0,4178.8
twospin,1,spinbase,opn,2,20.87675905900005,"[2.1689453125, 2.7158203125, 2.54443359375]","[1.8359375, 2.603515625, 2.51123046875]",2105.0,7114.6,12702.5,6351.25,1.675e-11,52.0,3.0,4.0,4178.6
persp,0,spinbase,per,4,27.40168581099988,"[2.27685546875, 2.52978515625, 2.49462890625]","[2.19775390625, 2.4794921875, 2.47802734375]",1911.0,7348.0,18068.3,4517.07,1.654e-11,52.0,3.0,4.0,5031.6
persp,0,spin,per,4,27.71627643299962,"[2.19775390625, 2.4794921875, 2.47802734375]","[2.44287109375, 2.5205078125, 2.49169921875]",2270.0,8077.1,17707.0,4426.74,1.747e-11,52.0,3.0,4.0,5031.6
persp,1,spin,per,4,27.90927353999996,"[2.44287109375, 2.5205078125, 2.49169921875]","[2.35595703125, 2.48779296875, 2.48046875]",2060.0,7520.3,18225.2,4556.3,1.801e-11,52.0,3.0,4.0,5031.7
persp,1,spinbase,per,4,30.436474872999952,"[2.35595703125, 2.48779296875, 2.48046875]","[2.43310546875, 2.49072265625, 2.48046875]",1986.0,8484.1,19699.3,4924.81,1.503e-11,52.0,3.0,4.0,5031.6
pack4,0,spinbase,opn,4,33.368141866000315,"[1.47412109375, 2.17822265625, 2.36962890625]","[1.5185546875, 2.109375, 2.33984375]",2114.0,8774.4,21024.8,5256.21,1.74e-11,52.0,3.0,4.0,5031.7
pack4,0,packed,opn,4,35.125339382999755,"[1.5185546875, 2.109375, 2.33984375]","[1.6787109375, 2.08154296875, 2.32177734375]",2483.0,10280.3,22562.5,5640.63,1.716e-11,52.0,3.0,4.0,5031.7
pack4,1,packed,opn,4,28.891405395999755,"[1.6787109375, 2.08154296875, 2.32177734375]","[1.80126953125, 2.0732421875, 2.31103515625]",2199.0,8251.4,18154.9,4538.72,1.668e-11,52.0,3.0,4.0,5031.5
pack4,1,spinbase,opn,4,29.77442237000014,"[1.80126953125, 2.0732421875, 2.31103515625]","[2.19287109375, 2.13427734375, 2.32421875]",2425.0,10073.7,17755.2,4438.8,1.651e-11,52.0,3.0,4.0,5031.7
pack2,0,spinbase,opn,2,20.988496596999994,"[2.09716796875, 2.115234375, 2.31689453125]","[2.21044921875, 2.14013671875, 2.32080078125]",1861.0,7290.2,12679.4,6339.68,1.698e-11,52.0,3.0,4.0,4178.5
pack2,0,packed,opn,2,23.641513411000233,"[2.21044921875, 2.14013671875, 2.32080078125]","[2.01806640625, 2.09716796875, 2.30078125]",2125.0,8552.9,13836.5,6918.24,1.702e-11,52.0,3.0,4.0,4178.6
pack2,1,packed,opn,2,27.61717137400001,"[2.01806640625, 2.09716796875, 2.30078125]","[2.0947265625, 2.10546875, 2.29736328125]",2149.0,9038.4,17410.5,8705.26,1.565e-11,52.0,3.0,4.0,4178.6
pack2,1,spinbase,opn,2,23.60283277999997,"[2.0947265625, 2.10546875, 2.29736328125]","[2.14501953125, 2.11376953125, 2.2939453125]",2076.0,8876.9,13697.9,6848.93,1.649e-11,52.0,3.0,4.0,4178.6
packp,0,spinbase,per,4,30.455411041999923,"[2.14501953125, 2.11376953125, 2.2939453125]","[2.169921875, 2.11962890625, 2.28857421875]",1966.0,7919.5,20207.8,5051.96,1.755e-11,52.0,3.0,4.0,5031.8
packp,0,packed,per,4,28.746642529999917,"[2.169921875, 2.11962890625, 2.28857421875]","[2.1328125, 2.10888671875, 2.2783203125]",3155.0,9105.3,17688.7,4422.17,1.657e-11,52.0,3.0,4.0,5031.7
packp,1,packed,per,4,28.3329262820007,"[2.1328125, 2.10888671875, 2.2783203125]","[2.17041015625, 2.11669921875, 2.27587890625]",2179.0,7797.9,18254.2,4563.55,1.641e-11,52.0,3.0,4.0,5031.7
packp,1,spinbase,per,4,31.57251610899948,"[2.17041015625, 2.11669921875, 2.27587890625]","[2.06005859375, 2.0888671875, 2.2607421875]",2665.0,10337.8,19138.0,4784.5,1.941e-11,52.0,3.0,4.0,5031.5
```

## Rejected trial diffs

These source diffs are for reproducing the observed variation. Apply each
separately to #8. Keep the alternative kernels out of production.

### Prototype, spin

```diff
--- a/src/dirac/mrhs.rs
+++ b/src/dirac/mrhs.rs
@@ -96,6 +96,71 @@
     [p[0],p[1],p[2],p[3],p[4],p[5], p[6],p[7],p[8],p[9],p[10],p[11], c0.0,c0.1,c1.0,c1.1,c2.0,c2.1]
 }
 
+
+// Each four-RHS complex component is contiguous [re;4] [im;4]. Broadcast
+// each link coefficient once. The imaginary update uses i*h = [-im, re].
+// Preserve the multiply followed by five FMAs in each component.
+// SAFETY: caller checks AVX2+FMA, two 96-float sites, 18-float link and
+// HOP_CFG spin indices. Each load/store spans one complete complex tile.
+#[cfg(target_arch = "x86_64")]
+#[inline(never)]
+#[target_feature(enable = "avx2,fma")]
+unsafe fn bismuth_ukr_dslash_f32_pair(
+    src: *const f32, dst: *mut f32, u: *const f32, q0: usize, q1: usize,
+    p0: u8, p1: u8, r0: u8, r1: u8,
+) {
+    let sign = _mm256_setr_ps(-0.,-0.,-0.,-0.,0.,0.,0.,0.);
+    let turn = |v| _mm256_xor_ps(_mm256_permute2f128_ps::<1>(v,v), sign);
+    let add = |a,b,mode| match mode {
+        0 => _mm256_add_ps(a,b), 1 => _mm256_sub_ps(a,b),
+        2 => _mm256_add_ps(a,turn(b)), _ => _mm256_sub_ps(a,turn(b)),
+    };
+    for (sp,q,p,r) in [(0,q0,p0,r0),(1,q1,p1,r1)] {
+        // SAFETY: sp and q are in 0..4, colour in 0..3, 8 floats per component.
+        let project = |c: usize| unsafe {
+            add(_mm256_loadu_ps(src.add((3*sp+c)*8)), _mm256_loadu_ps(src.add((3*q+c)*8)), p)
+        };
+        let (x,y,z) = (project(0),project(1),project(2));
+        let (ix,iy,iz) = (turn(x),turn(y),turn(z));
+        for c in 0..3 {
+            // SAFETY: 3 rows of 6 link coefficients, sites as above.
+            unsafe {
+                let row = u.add(c*6);
+                let mut a = _mm256_mul_ps(_mm256_set1_ps(*row),x);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(1)),ix,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(2)),y,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(3)),iy,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(4)),z,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(5)),iz,a);
+                let (hi,lo) = (dst.add((3*sp+c)*8),dst.add((3*q+c)*8));
+                _mm256_storeu_ps(hi,_mm256_add_ps(_mm256_loadu_ps(hi),a));
+                _mm256_storeu_ps(lo,add(_mm256_loadu_ps(lo),a,r));
+            }
+        }
+    }
+}
+
+#[test]
+#[cfg(target_arch = "x86_64")]
+fn pair_matches_four_lane_hops() {
+    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return }
+    for seed in 0..19 {
+        let value = |i: usize| ((i*11+seed*3)%29) as f32 / 13. - 1.;
+        let src: [f32; 96] = std::array::from_fn(value);
+        let link: [f32; 18] = std::array::from_fn(|i| value(i*3));
+        let mut a: [f32; 96] = std::array::from_fn(|i| value(95-i));
+        let mut b = a;
+        for (u,v,p,q,r,s) in HOP_CFG.into_iter().flatten() {
+            // SAFETY: AVX2 and FMA detected, arrays match site and link layouts.
+            unsafe {
+                bismuth_ukr_dslash_f32_w4(src.as_ptr(),a.as_mut_ptr(),link.as_ptr(),u,v,p,q,r,s);
+                bismuth_ukr_dslash_f32_pair(src.as_ptr(),b.as_mut_ptr(),link.as_ptr(),u,v,p,q,r,s);
+            }
+            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
+        }
+    }
+}
+
 macro_rules! define_avx2_kernels {
     (fn $dslash:ident, fn $clover:ident, $T:ty, $W:expr, $V:ty, $Cl:ty,
      $set1:ident, $load:ident, $store:ident, $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $fnmadd:ident) => {
@@ -385,10 +450,10 @@
                             prep_u_f32(&self.links12_f32[(base_in + nb) * 4 + mu], true, sb),
                         );
                         let (cf, cb) = (HOP_CFG[mu][0], HOP_CFG[mu][1]);
-                        // SAFETY: SSE+FMA are covered by the AVX2+FMA check; every tile has 96 f32 values.
+                        // SAFETY: AVX2+FMA checked, neighbor and spin indices validated; every tile has 96 f32 values.
                         unsafe {
-                            bismuth_ukr_dslash_f32_w4(xp.ptr().add(nf * 96), l1.as_mut_ptr(), uf.as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
-                            bismuth_ukr_dslash_f32_w4(xp.ptr().add(nb * 96), l1.as_mut_ptr(), ub.as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
+                            bismuth_ukr_dslash_f32_pair(xp.ptr().add(nf * 96), l1.as_mut_ptr(), uf.as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
+                            bismuth_ukr_dslash_f32_pair(xp.ptr().add(nb * 96), l1.as_mut_ptr(), ub.as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
                         }
                     }
                     // SAFETY: `l1`, the output tile, and an optional diagonal tile each contain 96 f32 values.
```

### Integrated, packed

```diff
--- a/src/dirac/mrhs.rs
+++ b/src/dirac/mrhs.rs
@@ -96,8 +96,73 @@
     [p[0],p[1],p[2],p[3],p[4],p[5], p[6],p[7],p[8],p[9],p[10],p[11], c0.0,c0.1,c1.0,c1.1,c2.0,c2.1]
 }
 
+/// Each four-RHS colour is contiguous, with four real and four imaginary lanes.
+/// Broadcast each link coefficient once. The imaginary update uses `i*h = [-im, re]`.
+/// Preserve the multiply followed by five FMAs in each component.
+/// # Safety
+/// Caller checks AVX2+FMA, two 96-float sites, 18-float link and
+/// HOP_CFG spin indices. Each load/store spans one complete complex tile.
+#[cfg(target_arch = "x86_64")]
+#[inline(never)]
+#[target_feature(enable = "avx2,fma")]
+pub unsafe fn bismuth_ukr_dslash_f32_w4(
+    src: *const f32, dst: *mut f32, u: *const f32,
+    q0_sp: usize, q1_sp: usize, pmode0: u8, pmode1: u8, rmode0: u8, rmode1: u8,
+) {
+    let sign = _mm256_setr_ps(-0.,-0.,-0.,-0.,0.,0.,0.,0.);
+    let turn = |v| _mm256_xor_ps(_mm256_permute2f128_ps::<1>(v,v), sign);
+    let add = |a,b,mode| match mode {
+        0 => _mm256_add_ps(a,b), 1 => _mm256_sub_ps(a,b),
+        2 => _mm256_add_ps(a,turn(b)), _ => _mm256_sub_ps(a,turn(b)),
+    };
+    for (sp,q,p,r) in [(0,q0_sp,pmode0,rmode0),(1,q1_sp,pmode1,rmode1)] {
+        // SAFETY: sp and q are in 0..4, colour in 0..3, 8 floats per component.
+        let project = |c: usize| unsafe {
+            add(_mm256_loadu_ps(src.add((3*sp+c)*8)), _mm256_loadu_ps(src.add((3*q+c)*8)), p)
+        };
+        let (x,y,z) = (project(0),project(1),project(2));
+        let (ix,iy,iz) = (turn(x),turn(y),turn(z));
+        for c in 0..3 {
+            // SAFETY: 3 rows of 6 link coefficients, sites as above.
+            unsafe {
+                let row = u.add(c*6);
+                let mut a = _mm256_mul_ps(_mm256_set1_ps(*row),x);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(1)),ix,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(2)),y,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(3)),iy,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(4)),z,a);
+                a = _mm256_fmadd_ps(_mm256_set1_ps(*row.add(5)),iz,a);
+                let (hi,lo) = (dst.add((3*sp+c)*8),dst.add((3*q+c)*8));
+                _mm256_storeu_ps(hi,_mm256_add_ps(_mm256_loadu_ps(hi),a));
+                _mm256_storeu_ps(lo,add(_mm256_loadu_ps(lo),a,r));
+            }
+        }
+    }
+}
+
+#[test]
+#[cfg(target_arch = "x86_64")]
+fn pair_matches_four_lane_hops() {
+    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return }
+    for seed in 0..19 {
+        let value = |i: usize| ((i*11+seed*3)%29) as f32 / 13. - 1.;
+        let src: [f32; 96] = std::array::from_fn(value);
+        let link: [f32; 18] = std::array::from_fn(|i| value(i*3));
+        let mut a: [f32; 96] = std::array::from_fn(|i| value(95-i));
+        let mut b = a;
+        for (u,v,p,q,r,s) in HOP_CFG.into_iter().flatten() {
+            // SAFETY: AVX2 and FMA detected, arrays match site and link layouts.
+            unsafe {
+                reference_hop_f32_w4(src.as_ptr(),a.as_mut_ptr(),link.as_ptr(),u,v,p,q,r,s);
+                bismuth_ukr_dslash_f32_w4(src.as_ptr(),b.as_mut_ptr(),link.as_ptr(),u,v,p,q,r,s);
+            }
+            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
+        }
+    }
+}
+
 macro_rules! define_avx2_kernels {
-    (fn $dslash:ident, fn $clover:ident, $T:ty, $W:expr, $V:ty, $Cl:ty,
+    ($(#[$attr:meta])* fn $dslash:ident, fn $clover:ident, $T:ty, $W:expr, $V:ty, $Cl:ty,
      $set1:ident, $load:ident, $store:ident, $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $fnmadd:ident) => {
         /// Spill-free AVX2 mRHS single-hop + spin-project/reconstruct kernel (<= 10 live YMM, 0 stack spills).
         /// `u` points to 18 floats (already reconstructed 3x3 SU(3) link, pre-scaled by `bc * (-0.5)`, conjugated+transposed if `plus`).
@@ -106,6 +171,7 @@
         #[cfg(target_arch = "x86_64")]
         #[inline(never)]
         #[target_feature(enable = "avx2,fma")]
+        $(#[$attr])*
         pub unsafe fn $dslash(
             src: *const $T, dst: *mut $T, u: *const $T,
             q0_sp: usize, q1_sp: usize, pmode0: u8, pmode1: u8, rmode0: u8, rmode1: u8,
@@ -213,7 +279,7 @@
     _mm256_fmadd_ps, _mm256_fnmadd_ps
 );
 define_avx2_kernels!(
-    fn bismuth_ukr_dslash_f32_w4, fn bismuth_ukr_clover_f32_w4, f32, 4, __m128, CloverF32,
+    #[cfg(test)] fn reference_hop_f32_w4, fn bismuth_ukr_clover_f32_w4, f32, 4, __m128, CloverF32,
     _mm_set1_ps, _mm_loadu_ps, _mm_storeu_ps, _mm_add_ps, _mm_sub_ps, _mm_mul_ps,
     _mm_fmadd_ps, _mm_fnmadd_ps
 );
@@ -385,7 +451,7 @@
                             prep_u_f32(&self.links12_f32[(base_in + nb) * 4 + mu], true, sb),
                         );
                         let (cf, cb) = (HOP_CFG[mu][0], HOP_CFG[mu][1]);
-                        // SAFETY: SSE+FMA are covered by the AVX2+FMA check; every tile has 96 f32 values.
+                        // SAFETY: AVX2+FMA checked, neighbor and spin indices validated; every tile has 96 f32 values.
                         unsafe {
                             bismuth_ukr_dslash_f32_w4(xp.ptr().add(nf * 96), l1.as_mut_ptr(), uf.as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
                             bismuth_ukr_dslash_f32_w4(xp.ptr().add(nb * 96), l1.as_mut_ptr(), ub.as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
```
