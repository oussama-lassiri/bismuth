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

int main(void) {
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
    printf("CABI_CONFORMANCE_PASS\n");
    return 0;
}
