//! Batched GEMM: many products with uniform shapes and flags, spread across the pool. Each item goes straight to the
//! public single-call entry point, which runs serially (thread-local buffers) inside a pool job, or with its own
//! parallelism when `plan` keeps a few expensive items on the caller.
use crate::{Layout, Transpose};
use std::sync::Mutex;
type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
/// (g, participants): all items as one chunk on the caller when there is one thread or one item, the total work
/// batch * m * n * max(k, 1) is under 2^20, or a few expensive items (batch <= threads / 3, threads >= 8, m, n, k >=
/// 256 and m * n * k >= 2^26) would leave most of the pool idle; on the caller each item's GEMM keeps its own
/// parallelism. Else chunks of g items on the pool, each item serial, participants capped at the chunk count.
fn plan(batch: usize, m: usize, n: usize, k: usize) -> (usize, usize) {
    let threads = crate::pool::threads();
    let work = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k.max(1));
    let item = m.saturating_mul(n).saturating_mul(k);
    let few = threads >= 8 && batch <= threads / 3 && m.min(n).min(k) >= 256 && item >= 1 << 26;
    if threads == 1 || batch == 1 || work < 1 << 20 || few { return (batch, 1); }
    let g = (batch / (8 * threads)).max(1);
    (g, threads.min(batch.div_ceil(g)))
}
/// Runs `f` on every chunk: in order on the caller for one participant, else on the pool, participants pulling from one
/// Mutex'd iterator whose guard is dropped before `f` runs (so chunks run concurrently and an item panic never poisons it).
fn drive<P: Send>(p: usize, chunks: impl Iterator<Item = P> + Send, f: impl Fn(P) + Sync) {
    if p == 1 { return chunks.for_each(f); }
    let chunks = Mutex::new(chunks);
    let next = || chunks.lock().unwrap().next(); // the guard drops when `next` returns, before `f`
    crate::pool::run(p, &|| while let Some(ch) = next() { f(ch) });
}
/// Pointer form. Every item is checked before any work, so a bad item leaves all of C untouched.
#[allow(clippy::too_many_arguments)]
fn batched<T: Copy + Send + Sync>(gemm: Gemm<T>, layout: Layout, ta: Transpose, tb: Transpose, m: usize, n: usize,
        k: usize, alpha: T, a: &[&[T]], lda: usize, b: &[&[T]], ldb: usize, beta: T, c: &mut [&mut [T]], ldc: usize) {
    assert!(a.len() == b.len() && b.len() == c.len(), "bismuth::gemm_batched: {} A, {} B, {} C items", a.len(), b.len(), c.len());
    crate::check(layout, ta, tb, m, n, k, usize::MAX, lda, usize::MAX, ldb, usize::MAX, ldc); // uniform arguments
    for ((a, b), c) in a.iter().zip(b).zip(c.iter()) { crate::check(layout, ta, tb, m, n, k, a.len(), lda, b.len(), ldb, c.len(), ldc) }
    if c.is_empty() || m == 0 || n == 0 { return; }
    let (g, p) = plan(c.len(), m, n, k);
    drive(p, c.chunks_mut(g).enumerate(), |(j, cs)| for (t, ci) in cs.iter_mut().enumerate() {
        gemm(layout, ta, tb, m, n, k, alpha, a[j * g + t], lda, b[j * g + t], ldb, beta, ci, ldc)
    });
}
/// Strided form: item i starts at i * stride. The last item has the largest offsets (checked) and the shortest tails,
/// so checking it checks every item. C items must not overlap: stride_c >= the minimal C extent unless batch <= 1.
#[allow(clippy::too_many_arguments)]
fn strided<T: Copy + Send + Sync>(gemm: Gemm<T>, layout: Layout, ta: Transpose, tb: Transpose, m: usize, n: usize,
        k: usize, alpha: T, a: &[T], lda: usize, sa: usize, b: &[T], ldb: usize, sb: usize, beta: T, c: &mut [T],
        ldc: usize, sc: usize, batch: usize) {
    let (minor, major) = if layout == Layout::ColMajor { (m, n) } else { (n, m) };
    let extent = if minor == 0 || major == 0 { 0 } else { ldc.saturating_mul(major - 1).saturating_add(minor) };
    assert!(batch <= 1 || sc >= extent, "bismuth::gemm_strided_batched: stride_c={sc} < C extent {extent}");
    let last = batch.saturating_sub(1);
    let off = |s: usize| last.checked_mul(s).unwrap_or_else(|| panic!("bismuth::gemm_strided_batched: {last} * stride {s} overflows usize"));
    let tail = |len: usize, s: usize| if batch == 0 { usize::MAX } else { len.saturating_sub(off(s)) }; // 0: uniform only
    crate::check(layout, ta, tb, m, n, k, tail(a.len(), sa), lda, tail(b.len(), sb), ldb, tail(c.len(), sc), ldc);
    if batch == 0 || m == 0 || n == 0 { return; }
    // Vectors (stride >= k) times one shared matrix: one GEMM with the vectors as columns (ColMajor) or rows (RowMajor),
    // taken only when k > 128 and the merged output is wide and the work large, so the sum grouping stays as per item.
    let col = layout == Layout::ColMajor;
    let vecs = if col { sa == 0 && tb == Transpose::NoTrans && sb >= k } else { sb == 0 && ta == Transpose::NoTrans && sa >= k };
    // Bound the two shared panel sets to about 48 MiB including the widest f64 reduction.
    if major == 1 && vecs && k > 128 && batch >= 48 && minor >= 128 && minor.saturating_add(batch) <= 8192
        && batch.saturating_mul(minor).saturating_mul(k) >= 1 << 24 {
        let (mm, nn, lda, ldb) = if col { (m, batch, lda, sb) } else { (batch, n, sa, ldb) };
        return gemm(layout, ta, tb, mm, nn, k, alpha, a, lda, b, ldb, beta, c, sc);
    }
    // Item i's C is the i-th chunk of s (one item takes all of c, any stride; s >= extent >= 1 here). Trimming c to
    // batch * s makes chunks_mut(s) yield exactly batch items, since the last item starts inside c.
    let s = if batch == 1 { c.len() } else { sc };
    let len = c.len().min(batch.saturating_mul(s));
    let (g, p) = plan(batch, m, n, k);
    drive(p, c[..len].chunks_mut(g.saturating_mul(s)).enumerate(), |(j, cs)| for (t, ci) in cs.chunks_mut(s).enumerate() {
        let i = j * g + t; // A or B may be unused (k == 0) and shorter than the offset
        gemm(layout, ta, tb, m, n, k, alpha, a.get(i * sa..).unwrap_or(&[]), lda, b.get(i * sb..).unwrap_or(&[]), ldb, beta, ci, ldc)
    });
}
/// Batched [`crate::gemm_f64`]: `C[i] <- alpha * op(A[i]) * op(B[i]) + beta * C[i]` for every i, with one shape, one
/// set of flags and one set of leading dimensions for the whole batch (CBLAS semantics per item). Items run in parallel,
/// or in turn with each product parallel when they are few and large.
///
/// # Panics
/// If `a`, `b` and `c` differ in length, or any item fails [`crate::gemm_f64`]'s checks; all are checked before any work.
#[allow(clippy::too_many_arguments)]
pub fn gemm_batched_f64(layout: Layout, transa: Transpose, transb: Transpose, m: usize, n: usize, k: usize, alpha: f64,
        a: &[&[f64]], lda: usize, b: &[&[f64]], ldb: usize, beta: f64, c: &mut [&mut [f64]], ldc: usize) {
    let _timer = crate::supervisor::monitor::enter("gemm_batched_f64");
    batched(crate::gemm_f64, layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Single-precision [`gemm_batched_f64`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_batched_f32(layout: Layout, transa: Transpose, transb: Transpose, m: usize, n: usize, k: usize, alpha: f32,
        a: &[&[f32]], lda: usize, b: &[&[f32]], ldb: usize, beta: f32, c: &mut [&mut [f32]], ldc: usize) {
    let _timer = crate::supervisor::monitor::enter("gemm_batched_f32");
    batched(crate::gemm_f32, layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Strided batched [`crate::gemm_f64`]: item i (i < batch) uses `a[i*stride_a..]`, `b[i*stride_b..]` and
/// `c[i*stride_c..]`, otherwise as [`gemm_batched_f64`]. A and B items may overlap (they are only read).
///
/// # Panics
/// If C items overlap (batch > 1 and stride_c < `ldc * (major - 1) + minor`), an offset overflows, or any item fails
/// [`crate::gemm_f64`]'s checks; all are checked before any work.
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided_batched_f64(layout: Layout, transa: Transpose, transb: Transpose, m: usize, n: usize, k: usize,
        alpha: f64, a: &[f64], lda: usize, stride_a: usize, b: &[f64], ldb: usize, stride_b: usize, beta: f64,
        c: &mut [f64], ldc: usize, stride_c: usize, batch: usize) {
    let _timer = crate::supervisor::monitor::enter("gemm_strided_batched_f64");
    strided(crate::gemm_f64, layout, transa, transb, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch)
}
/// Single-precision [`gemm_strided_batched_f64`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided_batched_f32(layout: Layout, transa: Transpose, transb: Transpose, m: usize, n: usize, k: usize,
        alpha: f32, a: &[f32], lda: usize, stride_a: usize, b: &[f32], ldb: usize, stride_b: usize, beta: f32,
        c: &mut [f32], ldc: usize, stride_c: usize, batch: usize) {
    let _timer = crate::supervisor::monitor::enter("gemm_strided_batched_f32");
    strided(crate::gemm_f32, layout, transa, transb, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch)
}
#[test]
fn plan_policy() {
    let t = crate::pool::threads(); // 8 under the 8-core test mask; the old policy is the fallback elsewhere
    let old = |b: usize| if t == 1 { (b, 1) } else { let g = (b / (8 * t)).max(1); (g, t.min(b.div_ceil(g))) };
    let own = |b: usize| if t >= 8 && b <= t / 3 { (b, 1) } else { old(b) };
    assert_eq!(plan(2, 1024, 1024, 1024), own(2));
    assert_eq!(plan(2, 512, 512, 512), own(2));
    assert_eq!(plan(t / 3 + 1, 1024, 1024, 1024), old(t / 3 + 1)); // too many items
    assert_eq!(plan(2, 256, 256, 256), old(2)); // 2^24 per item
    assert_eq!(plan(2, 1 << 15, 1 << 15, 128), old(2)); // k < 256
    assert_eq!((plan(1, 4, 4, 4), plan(64, 8, 8, 8), plan(0, 0, 0, 0)), ((1, 1), (64, 1), (0, 1)));
    if t == 8 { assert_eq!((plan(2, 1024, 1024, 1024), plan(4, 1024, 1024, 1024)), ((2, 1), (1, 4))) }
    crate::pool::run(2, &|| assert_eq!(plan(4, 1024, 1024, 1024), (4, 1))); // nested: serial on the caller
}
#[test]
fn vectors_as_columns() {
    let (k, w, batch) = (1024, 256, 64); // 64 * 256 * 1024 = 2^24, the smallest merged work
    let f = |n: usize| (0..n).map(|i| ((i * 7 % 13) as f64 - 6.0) / 7.0 + 0.1).collect::<Vec<f64>>(); // inexact: checks the sum grouping bitwise
    for col in [true, false] {
        let (layout, ta, tb, m, n) = if col { (Layout::ColMajor, Transpose::Trans, Transpose::NoTrans, w, 1) }
            else { (Layout::RowMajor, Transpose::NoTrans, Transpose::Trans, 1, w) };
        let (sv, sc) = (k + 3, w + 5); // pitches unlike the item leading dimensions k + 1 and w + 2; minimum lengths
        let (shared, vecs, out) = (f((w - 1) * (k + 1) + k), f((batch - 1) * sv + k), f((batch - 1) * sc + w));
        let (a, sa, b, sb) = if col { (&shared, 0, &vecs, sv) } else { (&vecs, sv, &shared, 0) };
        let (mut got, mut want) = (out.clone(), out);
        gemm_strided_batched_f64(layout, ta, tb, m, n, k, 1.5, a, k + 1, sa, b, k + 1, sb, -0.5, &mut got, w + 2, sc, batch);
        for i in 0..batch { crate::gemm_f64(layout, ta, tb, m, n, k, 1.5, &a[i * sa..], k + 1, &b[i * sb..], k + 1, -0.5, &mut want[i * sc..], w + 2) }
        assert_eq!(got, want);
    }
}
