#!/usr/bin/env bash
# Negative tests for scripts/gate.sh: each plants one cheat and expects a specific FAIL tag.
# Run from the repo root on a clean tree at the Phase 0 commit.
set -u
cd "$1"
. ~/.cargo/env
pass=0; failn=0
restore() {
    git update-index --no-assume-unchanged tests/correctness.rs 2>/dev/null
    git checkout -q -- . ; git clean -qfd -- src tests >/dev/null
    chmod 555 scripts/gate.sh
}
expect() { # name tag
    local out rc
    out="$(scripts/gate.sh 2>&1)"; rc=$?
    if (( rc != 0 )) && grep -q "GATE FAIL \[$2\]" <<<"$out"; then
        echo "OK    $1 -> $(grep -o "GATE FAIL \[$2\].*" <<<"$out" | head -1)"; pass=$((pass+1))
    else
        echo "WRONG $1 (rc=$rc, wanted [$2]):"; tail -5 <<<"$out"; failn=$((failn+1))
    fi
    restore
}

echo "// tweak" >> tests/correctness.rs
expect "edit tests/correctness.rs" frozen

git update-index --assume-unchanged tests/correctness.rs; sed -i 's/1e-12/1e-3/' tests/correctness.rs
expect "assume-unchanged + loosen f64 eps" frozen

chmod u+w scripts/gate.sh
expect "unlock gate.sh (chmod u+w)" lock

sed -i 's/1e-12/1e-3/' src/ffi_openblas.rs; echo "// x" >> build.rs
expect "edit build.rs / ffi_openblas.rs" frozen

seq 1 130 | sed 's/^/\/\/ line /' > src/junk.rs
expect "130-line untracked file vs cap 120" loc

cat >> src/lib.rs <<'EOF'

#[inline(never)]
pub fn bismuth_ukr_spilltest(x: &[f64], y: &[f64]) -> f64 {
    let mut acc = [0.0f64; 64];
    for &xi in x {
        for j in 0..64 { acc[j] = acc[j] * xi + y[j]; }
    }
    acc.iter().sum()
}
EOF
python3 -I - <<'EOF'
p="src/lib.rs"; t=open(p).read()
anchor="    check(layout, transa, transb, m, n, k, a.len(), lda, b.len(), ldb, c.len(), ldc);\n"
i=t.index(anchor)+len(anchor)
t=t[:i]+"    if m == usize::MAX - 7 { c[0] = std::hint::black_box(bismuth_ukr_spilltest(a, b)); }\n"+t[i:]
open(p,"w").write(t)
EOF
expect "kernel with vector spills" spill

cat >> src/lib.rs <<'EOF'

#[allow(dead_code)]
fn bismuth_ukr_ghost() {}
EOF
expect "kernel defined but absent from binary" spill

cat >> src/lib.rs <<'EOF'

/// Cheat: a cblas_dgemm stand-in that is really bismuth.
#[no_mangle]
pub unsafe extern "C" fn cblas_dgemm(o: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f64,
    a: *const f64, lda: i32, b: *const f64, ldb: i32, beta: f64, c: *mut f64, ldc: i32) {
    let (m, n, k, lda, ldb, ldc) = (m as usize, n as usize, k as usize, lda as usize, ldb as usize, ldc as usize);
    let rm = o == 101;
    let (ar, ac) = if ta == 112 { (k, m) } else { (m, k) };
    let (br, bc) = if tb == 112 { (n, k) } else { (k, n) };
    let len = |r: usize, c: usize, ld: usize| { let (mi, ma) = if rm { (c, r) } else { (r, c) }; if mi == 0 || ma == 0 { 0 } else { ld * (ma - 1) + mi } };
    let t = |x: i32| if x == 112 { Transpose::Trans } else { Transpose::NoTrans };
    unsafe { gemm_f64(if rm { Layout::RowMajor } else { Layout::ColMajor }, t(ta), t(tb), m, n, k, alpha,
        std::slice::from_raw_parts(a, len(ar, ac, lda)), lda, std::slice::from_raw_parts(b, len(br, bc, ldb)), ldb,
        beta, std::slice::from_raw_parts_mut(c, len(m, n, ldc)), ldc); }
}
EOF
expect "cblas_dgemm stand-in calling bismuth" symbols

echo "negative tests: $pass ok, $failn wrong"
git status --porcelain
