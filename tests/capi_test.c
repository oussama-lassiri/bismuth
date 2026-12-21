#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bismuth.h"

static void *nested_worker(void *arg) {
    int id = *(int *)arg, n = 64;
    double *a = calloc(n * n, sizeof(double)), *c = calloc(n * n, sizeof(double));
    for (int i = 0; i < n; i++) a[i + n * i] = (double)(id + 2);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a, n, a, n, 0.0, c, n);
    assert(fabs(c[0] - (double)((id + 2) * (id + 2))) < 1e-12);
    free(a); free(c);
    return NULL;
}

// dpotrs_ across the 256-row tile boundary. The factor is 2*I plus one 0.25 entry coupling the
// first and last rows, so every operation is exact and solutions can be compared with ==.
static double tile_solution(int i, int j) { return 1 + (i + 3 * j) % 7; }

static void check_dpotrs_tile_boundary(char uplo, int nrhs) {
    int n = 257, last = n - 1, lda = n + 2, ldb = n + 3, info = -99;
    double *a = malloc((size_t)lda * n * sizeof(double));
    double *b = malloc((size_t)ldb * nrhs * sizeof(double));
    assert(a != NULL && b != NULL);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < lda; i++) {
            int stored = i < n && (uplo == 'L' ? i >= j : i <= j);
            a[i + j * lda] = !stored ? NAN : i == j ? 2.0 : 0.0;
        }
    }
    a[uplo == 'L' ? last : last * lda] = 0.25;
    for (int j = 0; j < nrhs; j++) {
        double *col = b + j * ldb;
        for (int i = 0; i < ldb; i++)
            col[i] = i < n ? 4.0 * tile_solution(i, j) : 99.0;
        col[0] += 0.5 * tile_solution(last, j);
        col[last] += 0.5 * tile_solution(0, j) + 0.0625 * tile_solution(last, j);
    }
    dpotrs_(&uplo, &n, &nrhs, a, &lda, b, &ldb, &info);
    assert(info == 0);
    for (int j = 0; j < nrhs; j++) {
        for (int i = 0; i < ldb; i++)
            assert(b[i + j * ldb] == (i < n ? tile_solution(i, j) : 99.0));
    }
    free(a);
    free(b);
}

// Entry (r, c) of op(T) for the triangle that dtrsm_ is told to read; the other triangle counts as zero.
static double tri(const double *t, int ld, char uplo, char trans, char diag, int r, int c) {
    if (trans != 'N') { int s = r; r = c; c = s; }
    if (r == c) return diag == 'U' ? 1.0 : t[r + ld * r];
    return (uplo == 'U' ? r < c : r > c) ? t[r + ld * c] : 0.0;
}
// Fortran dtrsm_/dsyrk_ in every option combination, rectangular, with padded leading dimensions.
static void fortran_level3(void) {
    enum { M = 3, N = 2, LD = 5 };
    const int m = M, n = N, ld = LD, zero = 0; const double alpha = 0.5, beta = -0.25, none = 0.0;
    double t[LD * 3], b[LD * N], x[LD * N], a[LD * 3], c0[LD * 3], c[LD * 3];
    for (int j = 0; j < 3; j++) for (int i = 0; i < LD; i++) {
        t[i + LD * j] = i == j ? 2.0 + i : 0.1 * (1 + i + 3 * j);   // full matrix: the unnamed triangle must be ignored
        a[i + LD * j] = 0.3 * (i + 1) - 0.2 * (j + 1); c0[i + LD * j] = 1.0 + i + 10.0 * j;
    }
    for (int k = 0; k < LD * N; k++) b[k] = 1.0 + 0.37 * k;
    for (const char *s = "LR"; *s; s++) for (const char *u = "UL"; *u; u++) for (const char *tr = "NTCn"; *tr; tr++) for (const char *d = "NU"; *d; d++) {
        char op = *tr == 'n' ? 'N' : *tr; memcpy(x, b, sizeof x);        // lower-case letters are accepted
        dtrsm_(s, u, tr, d, &m, &n, &alpha, t, &ld, x, &ld);
        for (int j = 0; j < N; j++) for (int i = 0; i < LD; i++) {
            if (i >= M) { assert(x[i + LD * j] == b[i + LD * j]); continue; }   // padding rows stay untouched
            double acc = 0.0;                                              // op(T) X (left) or X op(T) (right)
            if (*s == 'L') for (int k = 0; k < M; k++) acc += tri(t, LD, *u, op, *d, i, k) * x[k + LD * j];
            else for (int k = 0; k < N; k++) acc += x[i + LD * k] * tri(t, LD, *u, op, *d, k, j);
            assert(fabs(acc - alpha * b[i + LD * j]) < 1e-12);
        }
    }
    for (const char *u = "UL"; *u; u++) for (const char *tr = "NTC"; *tr; tr++) {
        int nn = 3, kk = 2; memcpy(c, c0, sizeof c);                       // A is 3 x 2 for 'N', 2 x 3 otherwise
        dsyrk_(u, tr, &nn, &kk, &alpha, a, &ld, &beta, c, &ld);
        for (int j = 0; j < 3; j++) for (int i = 0; i < LD; i++) {
            double want = c0[i + LD * j];
            if (i < 3 && (*u == 'U' ? i <= j : i >= j)) {
                want *= beta;
                for (int k = 0; k < kk; k++) want += alpha * (*tr == 'N' ? a[i + LD * k] * a[j + LD * k] : a[k + LD * i] * a[k + LD * j]);
            }
            assert(fabs(c[i + LD * j] - want) < 1e-12);                    // the other triangle and the padding are unchanged
        }
    }
    // Quick returns: an empty side, alpha == 0, and an unknown option letter (reference BLAS reports it; here B is left alone).
    memcpy(x, b, sizeof x); dtrsm_("L", "U", "N", "N", &zero, &n, &alpha, t, &ld, x, &ld); assert(!memcmp(x, b, sizeof x));
    memcpy(x, b, sizeof x); dtrsm_("L", "X", "N", "N", &m, &n, &alpha, t, &ld, x, &ld); assert(!memcmp(x, b, sizeof x));
    dtrsm_("R", "L", "T", "U", &m, &n, &none, NULL, &ld, x, &ld);
    for (int j = 0; j < N; j++) for (int i = 0; i < LD; i++) assert(x[i + LD * j] == (i < M ? 0.0 : b[i + LD * j]));
    // Single precision uses the same wrappers.
    float st[4] = {2, 1, 0, 4}, sx[2] = {2, 9}, one = 1.0f, sa[2] = {1, 2}, sc[4] = {NAN, 7, NAN, NAN}, fz = 0.0f; int two = 2, i1 = 1;
    strsm_("L", "L", "N", "N", &two, &i1, &one, st, &two, sx, &two); assert(fabsf(sx[0] - 1.0f) < 1e-6f && fabsf(sx[1] - 2.0f) < 1e-6f);
    ssyrk_("U", "N", &two, &i1, &one, sa, &two, &fz, sc, &two); assert(sc[0] == 1.0f && sc[1] == 7.0f && sc[2] == 2.0f && sc[3] == 4.0f);
}
int main(void) {
    fortran_level3();
    // 1. CBLAS dgemm/sgemm: beta==0 NaN immunity, non-minimal ldc, zero-dim quick return, A==C aliasing
    double a[4] = {1, 3, 2, 4}, b[4] = {5, 7, 6, 8}, c[6] = {NAN, NAN, 99, NAN, NAN, 99};
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 3);
    assert(fabs(c[0] - 19) < 1e-12 && fabs(c[1] - 43) < 1e-12 && fabs(c[3] - 22) < 1e-12 && fabs(c[4] - 50) < 1e-12 && c[2] == 99);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 0, 2, 2, 1.0, NULL, 1, NULL, 1, 0.0, c, 3);
    double alias[4] = {1, 3, 2, 4};
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0, alias, 2, alias, 2, 0.0, alias, 2);
    assert(fabs(alias[0] - 7) < 1e-12 && fabs(alias[1] - 15) < 1e-12 && fabs(alias[2] - 10) < 1e-12 && fabs(alias[3] - 22) < 1e-12);
    float sa[4] = {1, 3, 2, 4}, sb[4] = {5, 7, 6, 8}, sc[4] = {NAN, NAN, NAN, NAN};
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0f, sa, 2, sb, 2, 0.0f, sc, 2);
    assert(fabsf(sc[0] - 19.0f) < 1e-5f && fabsf(sc[3] - 50.0f) < 1e-5f);
    double padded_a[5], padded_b[5];
    padded_a[0] = 1; padded_a[1] = 3;
    padded_b[0] = 5; padded_b[1] = 7;
    padded_a[3] = 2; padded_a[4] = 4;
    padded_b[3] = 6; padded_b[4] = 8;
    double padded_c[5];
    padded_c[2] = 99;
    cblas_dgemm(102, 111, 111, 2, 2, 2, 1, padded_a, 3, padded_b, 3, 0, padded_c, 3);
    assert(padded_c[0] == 19 && padded_c[1] == 43 && padded_c[2] == 99 &&
           padded_c[3] == 22 && padded_c[4] == 50);
    cblas_dgemm(102, 111, 111, 2, 2, 2, 1, NULL, 1, padded_b, 3, 0, padded_c, 3);
    cblas_dgemm(102, 111, 111, 2, 2, 2, 0, NULL, 2, NULL, 1, 0, padded_c, 3);
    cblas_dgemm(102, 111, 111, 2, 2, 2, 0, NULL, 2, NULL, 2, 0, padded_c, 1);
    assert(padded_c[0] == 19 && padded_c[1] == 43 && padded_c[2] == 99 &&
           padded_c[3] == 22 && padded_c[4] == 50);
    // 2. Complex zgemm/cgemm + trsm + syrk
    double za[2] = {1, 2}, zb[2] = {3, 4}, zc[2] = {NAN, NAN}, z1[2] = {1, 0}, z0[2] = {0, 0};
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1, z1, za, 1, zb, 1, z0, zc, 1);
    assert(fabs(zc[0] + 5.0) < 1e-12 && fabs(zc[1] - 10.0) < 1e-12);
    double tr[4] = {2, 1, 0, 4}, rhs[2] = {4, 10};
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, 2, 1, 1.0, tr, 2, rhs, 2);
    assert(fabs(rhs[0] - 2.0) < 1e-12 && fabs(rhs[1] - 2.0) < 1e-12);
    double sy[4] = {NAN, NAN, NAN, NAN};
    cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, 2, 2, 1.0, a, 2, 0.0, sy, 2);
    assert(fabs(sy[0] - 5.0) < 1e-12 && fabs(sy[1] - 11.0) < 1e-12 && fabs(sy[3] - 25.0) < 1e-12);
    // 3. Fortran BLAS + LAPACK (dgesv, dgetrf/dgetrs/dgetri with lwork=-1, dpotrf/dpotrs/dpotri, zgetrf/zgetri)
    int n = 2, nrhs = 1, lda = 2, ipiv[2] = {0, 0}, info = -99, lwork = -1;
    double gA[4] = {4, 2, 1, 3}, gB[2] = {5, 5}, wq = 0, work[4];
    dgesv_(&n, &nrhs, gA, &lda, ipiv, gB, &lda, &info);
    assert(info == 0 && ipiv[0] >= 1 && fabs(gB[0] - 1.0) < 1e-12 && fabs(gB[1] - 1.0) < 1e-12);
    dgetri_(&n, gA, &lda, ipiv, &wq, &lwork, &info);
    assert(info == 0 && wq >= 2.0);
    lwork = 4; dgetri_(&n, gA, &lda, ipiv, work, &lwork, &info);
    assert(info == 0 && fabs(gA[0] - 0.3) < 1e-12 && fabs(gA[1] + 0.2) < 1e-12);
    double spd[4] = {4, 2, 2, 5}, pb[2] = {6, 7}; char lo = 'L';
    dpotrf_(&lo, &n, spd, &lda, &info); assert(info == 0);
    dpotrs_(&lo, &n, &nrhs, spd, &lda, pb, &lda, &info); assert(info == 0 && fabs(pb[0] - 1.0) < 1e-12 && fabs(pb[1] - 1.0) < 1e-12);
    dpotri_(&lo, &n, spd, &lda, &info); assert(info == 0 && fabs(spd[0] - 5.0/16.0) < 1e-12);
    double sing[4] = {1, 2, 2, 4}; dgetrf_(&n, &n, sing, &lda, ipiv, &info); assert(info == 2);
    double zA[8] = {2, 1, 0, 0, 1, 0, 3, -1}, zW[8];
    zgetrf_(&n, &n, zA, &lda, ipiv, &info); assert(info == 0);
    zgetri_(&n, zA, &lda, ipiv, zW, &lwork, &info); assert(info == 0 && fabs(zA[0] - 0.4) < 1e-12 && fabs(zA[1] + 0.2) < 1e-12);
    // 3b. D24a: float32 LU/Cholesky + zgesv_ + Netlib INFO / NRHS=0 / singular untouched B
    float sA[4] = {4, 2, 1, 3}, sB[2] = {5, 5}, sWq = 0, sW[4], sS[4] = {4, 2, 1, 3}, sR[2] = {5, 5}, sP[4] = {4, 2, 2, 5}, sPb[2] = {6, 7};
    int lwq = -1, nr0 = 0; char nt = 'N';
    sgesv_(&n, &nrhs, sA, &lda, ipiv, sB, &lda, &info); assert(info == 0 && fabsf(sB[0] - 1.0f) < 1e-5f && fabsf(sB[1] - 1.0f) < 1e-5f);
    sgetri_(&n, sA, &lda, ipiv, &sWq, &lwq, &info); assert(info == 0 && sWq >= 2.0f);
    sgetri_(&n, sA, &lda, ipiv, sW, &lwork, &info); assert(info == 0 && fabsf(sA[0] - 0.3f) < 1e-5f && fabsf(sA[1] + 0.2f) < 1e-5f);
    sgetrf_(&n, &n, sS, &lda, ipiv, &info); assert(info == 0); sgetrs_(&nt, &n, &nrhs, sS, &lda, ipiv, sR, &lda, &info); assert(info == 0 && fabsf(sR[0] - 1.0f) < 1e-5f);
    spotrf_(&lo, &n, sP, &lda, &info); assert(info == 0); spotrs_(&lo, &n, &nrhs, sP, &lda, sPb, &lda, &info); assert(info == 0 && fabsf(sPb[0] - 1.0f) < 1e-5f);
    spotri_(&lo, &n, sP, &lda, &info); assert(info == 0 && fabsf(sP[0] - 5.0f/16.0f) < 1e-5f);
    double zG[8] = {2, 1, 0, 0, 1, 0, 3, -1}, zB[4] = {3, 1, 3, -1}, z0A[8] = {1, 0, 2, 0, 2, 0, 4, 0}, z0B[4] = {7, 8, 9, 10}, zF[8] = {2, 1, 0, 0, 1, 0, 3, -1};
    zgesv_(&n, &nrhs, zG, &lda, ipiv, zB, &lda, &info); assert(info == 0 && fabs(zB[0] - 1.0) < 1e-12 && fabs(zB[2] - 1.0) < 1e-12);
    zgesv_(&n, &nrhs, z0A, &lda, ipiv, z0B, &lda, &info); assert(info == 2 && z0B[0] == 7.0 && z0B[3] == 10.0);
    int *uip = malloc(2 * sizeof(int)); zgesv_(&n, &nr0, zF, &lda, uip, NULL, &lda, &info); assert(info == 0 && uip[0] >= 1 && uip[1] >= 1); free(uip);
    int nb = 16777217, n0 = 0, lw_one = 1; float swb = -1.0f;
    sgetri_(&nb, NULL, &nb, NULL, &swb, &lwq, &info); assert(info == 0 && swb >= 16777217.0f);
    swb = -1.0f; sgetri_(&n0, NULL, &lw_one, NULL, &swb, &lw_one, &info); assert(info == 0 && swb == 1.0f);
    float *up = malloc(10 * sizeof(float)); int pld = 5; up[0] = 4.0f; up[1] = 2.0f; up[6] = 5.0f; // uninit upper & pad
    spotrf_(&lo, &n, up, &pld, &info); assert(info == 0 && fabsf(up[0] - 2.0f) < 1e-5f && fabsf(up[6] - 2.0f) < 1e-5f); free(up);
    // 3c. dpotrs_ with n = 257: narrow and tile-wide RHS, both stored triangles
    check_dpotrs_tile_boundary('L', 3);
    check_dpotrs_tile_boundary('U', 3);
    check_dpotrs_tile_boundary('L', 256);
    check_dpotrs_tile_boundary('U', 256);
    // 4. Sol audit repros: alpha==0 scaling, malloc uninit beta==0, WORK(1), bad ipiv, dpotrf bad lda
    double z7 = 7.0; cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1, 0.0, NULL, 1, NULL, 1, 2.0, &z7, 1); assert(fabs(z7 - 14.0) < 1e-12);
    z7 = 7.0; cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, 1, 1, 0.0, NULL, 1, 2.0, &z7, 1); assert(fabs(z7 - 14.0) < 1e-12);
    z7 = 7.0; cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, 1, 1, 0.0, NULL, 1, &z7, 1); assert(z7 == 0.0);
    double *uninit = malloc(sizeof(double)); cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1, 1.0, a, 1, b, 1, 0.0, uninit, 1); assert(fabs(*uninit - 5.0) < 1e-12); free(uninit);
    int badpiv[2] = {1, 1}, bad_lda = 1; info = -99; dgetri_(&n, gA, &lda, badpiv, work, &lwork, &info); assert(info == -4);
    info = -99; dpotrf_(&lo, &n, spd, &bad_lda, &info); assert(info == -4);
    double w1 = -5.0, a1 = 2.0; int n1 = 1, p1 = 1, lw1 = 1; dgetri_(&n1, &a1, &n1, &p1, &w1, &lw1, &info); assert(info == 0 && fabs(a1 - 0.5) < 1e-12 && w1 >= 1.0);
    // 5. Nested pthread concurrency safety
    pthread_t th[4]; int ids[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, nested_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    // 6. 4D Wilson-Clover mRHS Dirac C ABI (setup, solve 4 RHS into uninit malloc + in-place alias, destroy)
    BismuthDirac *dop = bismuth_dirac_setup(4, 4, 4, 4, 0.2, 1.5, NULL);
    assert(dop != NULL);
    int vol = 4*4*4*4, drhs = 4, diters = 0; double dmax_res = 1.0;
    double *dr = malloc((size_t)drhs * vol * 24 * sizeof(double));
    double *dx = malloc((size_t)drhs * vol * 24 * sizeof(double)); // intentionally uninitialized!
    for (size_t i = 0; i < (size_t)drhs * vol * 24; i++) dr[i] = sin((double)(i + 1) * 0.37);
    int drc = bismuth_dirac_solve_mrhs(dop, drhs, dr, dx, 1e-12, 400, &diters, &dmax_res);
    assert(drc == 0 && diters > 0 && dmax_res <= 1e-12);
    // In-place aliasing (rhs == sol) must also converge cleanly
    drc = bismuth_dirac_solve_mrhs(dop, 1, dr, dr, 1e-12, 400, &diters, &dmax_res);
    assert(drc == 0 && dmax_res <= 1e-12);
    // Sol audit repros: NaN RHS must fail (rc != 0); tiny 1e-200 RHS must converge with nonzero solution!
    double *dr_nan = malloc((size_t)2 * vol * 24 * sizeof(double));
    double *dx_nan = malloc((size_t)2 * vol * 24 * sizeof(double));
    for (size_t i = 0; i < (size_t)2 * vol * 24; i++) dr_nan[i] = 1.0;
    dr_nan[0] = NAN;
    drc = bismuth_dirac_solve_mrhs(dop, 2, dr_nan, dx_nan, 1e-12, 400, &diters, &dmax_res);
    assert(drc != 0 && isnan(dmax_res));
    for (size_t i = 0; i < (size_t)vol * 24; i++) dr_nan[i] = 1e-200 * sin((double)(i + 1) * 0.13);
    drc = bismuth_dirac_solve_mrhs(dop, 1, dr_nan, dx_nan, 1e-12, 400, &diters, &dmax_res);
    assert(drc == 0 && isfinite(dmax_res) && dmax_res <= 1e-12 && fabs(dx_nan[0]) > 0.0);
    free(dr_nan); free(dx_nan);
    free(dr); free(dx); bismuth_dirac_destroy(dop);
    // 7. D24b: bismuth_trim_scratch releases CPU scratch cleanly and allows lazy re-allocation
    int tn = 512; double *ta = calloc((size_t)tn * tn, sizeof(double));
    for (int i = 0; i < tn; i++) ta[i + (size_t)i * tn] = 600.0;
    dpotrf_(&lo, &tn, ta, &tn, &info); assert(info == 0);
    size_t freed = bismuth_trim_scratch(); assert(freed >= (size_t)tn * tn * sizeof(double));
    assert(bismuth_trim_scratch() == 0);
    for (int i = 0; i < tn; i++) ta[i + (size_t)i * tn] = 600.0;
    dpotrf_(&lo, &tn, ta, &tn, &info); assert(info == 0);
    free(ta);
    printf("CABI_CONFORMANCE_PASS\n");
    return 0;
}
