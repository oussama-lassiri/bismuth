#include "abi_full.h"

static void svd(const char *mode, int layout, int fortran)
{
    enum { M = 43, N = 31 };
    const lapack_int m = M, n = N, ld = M + 3;
    double a[CAP], original[M][N], u[CAP], vt[CAP], s[N + 1];
    FILL(a);
    FILL(u);
    FILL(vt);
    s[N] = SENTINEL;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            original[i][j] = sin(0.13 * (i + 1) * (j + 2))
                              + cos(0.09 * (i + 3) * (j + 1)) + (i == j ? 3 : 0);
            a[index_at(layout, ld, i, j)] = original[i][j];
        }

    lapack_int info = -1;
    if (fortran) {
        lapack_int lwork = -1, iwork[8 * N];
        double query = 0;
        LAPACK_dgesdd("S", &m, &n, a, &ld, s, u, &ld, vt, &ld, &query, &lwork,
                      iwork, &info);
        CHECK(info == 0 && query >= 1 && query <= 1000000);
        lwork = (lapack_int)query;
        double *work = calloc((size_t)lwork, sizeof(*work));
        CHECK(work != NULL);
        LAPACK_dgesdd("S", &m, &n, a, &ld, s, u, &ld, vt, &ld, work, &lwork,
                      iwork, &info);
        free(work);
    } else {
        info = LAPACKE_dgesdd(layout, 'S', m, n, a, ld, s, u, ld, vt, ld);
    }
    CHECK(info == 0 && s[N] == SENTINEL);
    PADDING(a, ld, m, n);
    PADDING(u, ld, m, n);
    PADDING(vt, ld, n, n);

    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            double reconstructed = 0;
            for (int k = 0; k < n; ++k)
                reconstructed += u[index_at(layout, ld, i, k)] * s[k]
                                 * vt[index_at(layout, ld, k, j)];
            NEAR(reconstructed, original[i][j]);
        }
    for (int i = 0; i < n; ++i) {
        CHECK(s[i] > 0 && (i == 0 || s[i - 1] >= s[i]));
        for (int j = 0; j < n; ++j) {
            double uu = 0, vv = 0;
            for (int k = 0; k < m; ++k)
                uu += u[index_at(layout, ld, k, i)] * u[index_at(layout, ld, k, j)];
            for (int k = 0; k < n; ++k)
                vv += vt[index_at(layout, ld, i, k)] * vt[index_at(layout, ld, j, k)];
            NEAR(uu, i == j);
            NEAR(vv, i == j);
        }
    }
}

int main(void)
{
    MODES(svd);
}
