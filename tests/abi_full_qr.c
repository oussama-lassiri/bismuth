#include "abi_full.h"

#define QR_ARGS(T, R) \
    lapack_int *m, lapack_int *n, lapack_int *nrhs, lapack_int *kmax, \
    R *abstol, R *reltol, T *a, lapack_int *lda, lapack_int *k, R *norm, \
    R *relative, lapack_int *jpiv, T *tau, T *work, lapack_int *lwork, \
    R *rwork, lapack_int *iwork, lapack_int *info

/* GEQP3RK is a Fortran export; the bundled headers do not declare it. */
extern void cgeqp3rk_(QR_ARGS(lapack_complex_float, float));
extern void zgeqp3rk_(QR_ARGS(lapack_complex_double, double));

static const double complex dense[4][4] = {
    {1 + I, 0, 0, 2 + I},
    {0, 3 - 4*I, 0, 3},
    {1, 0, 2 + I, 7},
    {0, 12, 0, -1}
};

static double complex entry(int i, int j, double tiny)
{
    if (!tiny) return dense[i][j];
    if (j == 3) return tiny * dense[i][j];
    if (i != j) return 0;
    return tiny * (j == 1 ? 2 : (j == 0 ? I : 4*I));
}

#define CHECK_QR(P, T, R, UNMQR, TOL) \
static void P##qr(const char *mode, double tiny, R reltol, lapack_int expected, int first_pivot) \
{ \
    const int layout = LAPACK_COL_MAJOR; \
    lapack_int m = 4, n = 3, nrhs = 1, kmax = 3, ld = 5, lwork = -1; \
    lapack_int rank = -1, info = -1, piv[4] = {0, 0, 0, 1234567}, iwork[3]; \
    R abstol = -1, max_norm = -1, rel_norm = -1, rwork[6]; \
    T a[CAP], qt[CAP], tau[4] = {0, 0, 0, SENTINEL}, work[CAP]; \
    FILL(a); \
    FILL(qt); \
    double scale = 0; \
    for (int j = 0; j < n + nrhs; ++j) \
        for (int i = 0; i < m; ++i) { \
            a[i + ld*j] = (T)entry(i, j, tiny); \
            if (j < n) scale = fmax(scale, cabs((double complex)a[i + ld*j])); \
        } \
    P##geqp3rk_(&m, &n, &nrhs, &kmax, &abstol, &reltol, a, &ld, &rank, &max_norm, \
                &rel_norm, piv, tau, work, &lwork, rwork, iwork, &info); \
    CHECK(info == 0 && creal(work[0]) >= n && creal(work[0]) <= CAP); \
    lwork = (lapack_int)creal(work[0]); \
    P##geqp3rk_(&m, &n, &nrhs, &kmax, &abstol, &reltol, a, &ld, &rank, &max_norm, \
                &rel_norm, piv, tau, work, &lwork, rwork, iwork, &info); \
    CHECK(info == 0 && rank == expected && piv[0] == first_pivot); \
    CHECK(piv[3] == 1234567 && tau[3] == SENTINEL); \
    for (int j = rank; j < n; ++j) CHECK(tau[j] == 0); \
    for (int j = 0; j < n + nrhs; ++j) { \
        CHECK(j == n || (piv[j] >= 1 && piv[j] <= n)); \
        for (int p = 0; p < j && j < n; ++p) CHECK(piv[p] != piv[j]); \
        for (int i = 0; i < m; ++i) \
            qt[i + ld*j] = (T)entry(i, j == n ? n : (int)piv[j] - 1, tiny); \
    } \
    lapack_int cols = n + nrhs; \
    UNMQR("L", "C", &m, &cols, &rank, a, &ld, tau, qt, &ld, work, &lwork, &info); \
    CHECK(info == 0); \
    PADDING(a, ld, m, cols); \
    PADDING(qt, ld, m, cols); \
    double residual_norm = 0, original_norm = 0; \
    for (int j = 0; j < cols; ++j) { \
        double residual_col = 0, original_col = 0; \
        for (int i = 0; i < m; ++i) { \
            double complex factor = (j < rank && i > j) ? 0 : (double complex)a[i + ld*j]; \
            CHECK(cabs((factor - (double complex)qt[i + ld*j]) / scale) < TOL); \
            original_col = hypot(original_col, cabs(entry(i, j, tiny) / scale)); \
            if (i >= rank) residual_col = hypot(residual_col, cabs(factor / scale)); \
        } \
        if (j < n) original_norm = fmax(original_norm, original_col); \
        if (j >= rank && j < n) residual_norm = fmax(residual_norm, residual_col); \
    } \
    CHECK(fabs((double)max_norm / scale - residual_norm) < TOL); \
    CHECK(fabs((double)rel_norm - residual_norm / original_norm) < TOL); \
}

CHECK_QR(c, lapack_complex_float, float, LAPACK_cunmqr, 5e-6)
CHECK_QR(z, lapack_complex_double, double, LAPACK_zunmqr, 1e-12)

int main(void)
{
    cqr("CGEQP3RK full rank", 0, -1, 3, 2);
    zqr("ZGEQP3RK full rank", 0, -1, 3, 2);
    cqr("CGEQP3RK relative truncation", 0, .2f, 1, 2);
    zqr("ZGEQP3RK relative truncation", 0, .2, 1, 2);
    cqr("CGEQP3RK tiny diagonal", 1e-30, -1, 3, 3);
    zqr("ZGEQP3RK tiny diagonal", 1e-280, -1, 3, 3);
    cqr("CGEQP3RK tiny diagonal truncation", 1e-30, .3f, 2, 3);
    zqr("ZGEQP3RK tiny diagonal truncation", 1e-280, .3, 2, 3);
}
