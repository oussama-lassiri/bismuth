#include "abi_full.h"

static void pencil(const char *mode, int layout, int fortran)
{
    const lapack_int n = 3, ld = 5;
    const lapack_complex_double original_a[3][3] = {
        {1 + I, 2, -I}, {1, 3 - I, 1}, {2 + I, -1, 2}
    };
    const lapack_complex_double original_b[3][3] = {
        {2, I, 0}, {-I, 3, 0}, {0, 0, 0}
    };
    lapack_complex_double a[CAP], b[CAP], vl[CAP], vr[CAP];
    lapack_complex_double alpha[4] = {0, 0, 0, SENTINEL};
    lapack_complex_double beta[4] = {0, 0, 0, SENTINEL};
    FILL(a);
    FILL(b);
    FILL(vl);
    FILL(vr);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[index_at(layout, ld, i, j)] = original_a[i][j];
            b[index_at(layout, ld, i, j)] = original_b[i][j];
        }

    lapack_int info = -1;
    if (fortran) {
        lapack_int lwork = -1;
        double rwork[8 * 3];
        lapack_complex_double query = 0;
        LAPACK_zggev("V", "V", &n, a, &ld, b, &ld, alpha, beta, vl, &ld, vr,
                     &ld, &query, &lwork, rwork, &info);
        CHECK(info == 0 && creal(query) >= 2 * n && creal(query) <= 100000);
        lwork = (lapack_int)creal(query);
        lapack_complex_double *work = calloc((size_t)lwork, sizeof(*work));
        CHECK(work != NULL);
        LAPACK_zggev("V", "V", &n, a, &ld, b, &ld, alpha, beta, vl, &ld, vr,
                     &ld, work, &lwork, rwork, &info);
        free(work);
    } else {
        info = LAPACKE_zggev(layout, 'V', 'V', n, a, ld, b, ld, alpha, beta, vl,
                             ld, vr, ld);
    }
    CHECK(info == 0);
    CHECK(alpha[3] == SENTINEL && beta[3] == SENTINEL);
    PADDING(a, ld, n, n);
    PADDING(b, ld, n, n);
    PADDING(vl, ld, n, n);
    PADDING(vr, ld, n, n);

    int infinite = 0;
    for (int k = 0; k < n; ++k) {
        double scale = cabs(alpha[k]) + cabs(beta[k]);
        CHECK(scale > 0 && isfinite(scale));
        infinite += cabs(beta[k]) < 1e-12 * scale;
        for (int j = 0; j < k; ++j)
            CHECK(cabs(alpha[k] * beta[j] - alpha[j] * beta[k]) > 1e-6 * scale);
        double left_norm = 0, right_norm = 0;
        for (int i = 0; i < n; ++i) {
            left_norm += cabs(vl[index_at(layout, ld, i, k)]);
            right_norm += cabs(vr[index_at(layout, ld, i, k)]);
            lapack_complex_double right = 0, left = 0;
            for (int j = 0; j < n; ++j) {
                right += (beta[k] * original_a[i][j] - alpha[k] * original_b[i][j])
                         * vr[index_at(layout, ld, j, k)];
                left += conj(vl[index_at(layout, ld, j, k)])
                        * (beta[k] * original_a[j][i] - alpha[k] * original_b[j][i]);
            }
            NEAR(right / scale, 0);
            NEAR(left / scale, 0);
        }
        CHECK(left_norm > 0.5 && right_norm > 0.5);
    }
    CHECK(infinite == 1);
}

static void helper(const char *mode, int layout, int fortran)
{
    const lapack_int m = 2, n = 3, ld = 5;
    const lapack_complex_double values[2][3] = {{3 + 4 * I, 2 * I, 0}, {1, 0, 2 - 2 * I}};
    lapack_complex_double a[CAP];
    FILL(a);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            a[index_at(layout, ld, i, j)] = values[i][j];

    double work[2];
    double norm = fortran ? LAPACK_zlange("I", &m, &n, a, &ld, work)
                          : LAPACKE_zlange(layout, 'I', m, n, a, ld);
    NEAR(norm, 7);
    PADDING(a, ld, m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            CHECK(a[index_at(layout, ld, i, j)] == values[i][j]);
}

int main(void)
{
    MODES(pencil);
    MODES(helper);
}
