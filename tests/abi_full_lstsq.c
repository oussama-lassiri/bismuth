#include "abi_full.h"

static void least_squares(const char *mode, int layout, int fortran)
{
    const lapack_int m = 5, n = 3, nrhs = 2, ld = 7;
    const double original_a[5][3] = {{1, 0, 1}, {0, 1, 1}, {1, 0, 1}, {0, 1, 1}, {2, -1, 1}};
    const double expected[3][2] = {{2, -2}, {3, 1}, {5, -1}};
    const double error[5] = {1, 2, -1, -2, 0};
    const double rcond = 1e-12;
    double a[CAP], b[CAP], s[4] = {0, 0, 0, SENTINEL}, original_b[5][2];
    FILL(a);
    FILL(b);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j)
            a[index_at(layout, ld, i, j)] = original_a[i][j];
        for (int j = 0; j < nrhs; ++j) {
            double rhs = (j == 0 ? 1 : -2) * error[i];
            for (int k = 0; k < n; ++k)
                rhs += original_a[i][k] * expected[k][j];
            original_b[i][j] = rhs;
            b[index_at(layout, ld, i, j)] = rhs;
        }
    }

    lapack_int info = -1, rank = -1;
    if (fortran) {
        lapack_int lwork = -1, liwork = 0;
        double query = 0;
        LAPACK_dgelsd(&m, &n, &nrhs, a, &ld, b, &ld, s, &rcond, &rank, &query,
                      &lwork, &liwork, &info);
        CHECK(info == 0 && query >= 1 && query <= 100000);
        CHECK(liwork > 0 && liwork <= 100000);
        lwork = (lapack_int)query;
        double *work = calloc((size_t)lwork, sizeof(*work));
        lapack_int *iwork = calloc((size_t)liwork, sizeof(*iwork));
        CHECK(work != NULL && iwork != NULL);
        LAPACK_dgelsd(&m, &n, &nrhs, a, &ld, b, &ld, s, &rcond, &rank, work,
                      &lwork, iwork, &info);
        free(iwork);
        free(work);
    } else {
        info = LAPACKE_dgelsd(layout, m, n, nrhs, a, ld, b, ld, s, rcond, &rank);
    }
    CHECK(info == 0 && rank == 2 && s[3] == SENTINEL);
    CHECK(s[0] >= s[1] && s[1] > 1 && s[2] >= 0);
    NEAR(s[2], 0);
    PADDING(a, ld, m, n);
    PADDING(b, ld, m, nrhs);

    for (int j = 0; j < nrhs; ++j) {
        for (int k = 0; k < n; ++k)
            NEAR(b[index_at(layout, ld, k, j)], expected[k][j]);
        for (int i = 0; i < m; ++i) {
            double residual = original_b[i][j];
            for (int k = 0; k < n; ++k)
                residual -= original_a[i][k] * b[index_at(layout, ld, k, j)];
            NEAR(residual, (j == 0 ? 1 : -2) * error[i]);
        }
    }
}

int main(void)
{
    MODES(least_squares);
}
