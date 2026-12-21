#include "abi_full.h"

static void real_geev(const char *mode, int layout, int fortran)
{
    /* A badly scaled, nonsymmetric matrix with eigenvalues 1 ± i. */
    const lapack_int n = 2, ld = 3, lwork = 32, unused_ld = 1;
    double a[CAP], wr[3] = {0, 0, SENTINEL}, wi[3] = {0, 0, SENTINEL}, work[32];
    float sa[CAP], swr[3] = {0, 0, SENTINEL}, swi[3] = {0, 0, SENTINEL}, swork[32];
    const double original[2][2] = {{1., 1e16}, {-1e-16, 1.}};
    FILL(a);
    FILL(sa);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            a[index_at(layout, ld, i, j)] = original[i][j];
            sa[index_at(layout, ld, i, j)] = (float)original[i][j];
        }

    lapack_int info = -1, sinfo = -1;
    if (fortran) {
        LAPACK_dgeev("N", "N", &n, a, &ld, wr, wi, NULL, &unused_ld,
                     NULL, &unused_ld, work, &lwork, &info);
        LAPACK_sgeev("N", "N", &n, sa, &ld, swr, swi, NULL, &unused_ld,
                     NULL, &unused_ld, swork, &lwork, &sinfo);
    } else {
        info = LAPACKE_dgeev(layout, 'N', 'N', n, a, ld, wr, wi, NULL, unused_ld, NULL, unused_ld);
        sinfo = LAPACKE_sgeev(layout, 'N', 'N', n, sa, ld, swr, swi, NULL, unused_ld, NULL, unused_ld);
    }
    CHECK(info == 0 && sinfo == 0);
    for (int i = 0; i < 2; ++i) {
        NEAR(wr[i], 1.);
        NEAR(fabs(wi[i]), 1.);
        CHECK(fabsf(swr[i] - 1.f) < 1e-5f && fabsf(fabsf(swi[i]) - 1.f) < 1e-5f);
    }
    CHECK(wi[0] > 0. && wi[0] == -wi[1] && swi[0] > 0.f && swi[0] == -swi[1]);
    CHECK(wr[2] == SENTINEL && wi[2] == SENTINEL && swr[2] == SENTINEL && swi[2] == SENTINEL);
    PADDING(a, ld, n, n);
    PADDING(sa, ld, n, n);
}

static void tridiagonal(const char *mode, int layout, int fortran, float scale)
{
    const lapack_int n = 3, ld = 5, il = 1, iu = 3, lwork = 54, liwork = 30;
    const float vl = 0, vu = 0;
    float d[] = {scale, 2.f * scale, 4.f * scale};
    float e[] = {0.1f * scale, 0.2f * scale, 0.f};
    float w[4] = {0, 0, 0, SENTINEL}, z[CAP], work[54];
    lapack_int info = -1, m = 0, support[6], iwork[30];
    lapack_logical tryrac = 1;
    FILL(z);
    if (fortran)
        LAPACK_sstemr("V", "A", &n, d, e, &vl, &vu, &il, &iu, &m, w, z,
                      &ld, &n, support, &tryrac, work, &lwork, iwork, &liwork, &info);
    else
        info = LAPACKE_sstemr(layout, 'V', 'A', n, d, e, vl, vu, il, iu,
                              &m, w, z, ld, n, support, &tryrac);
    CHECK(info == 0 && m == n && w[0] < w[1] && w[1] < w[2] && w[3] == SENTINEL);
    PADDING(z, ld, n, n);
    for (int j = 0; j < m; ++j) {
        double x = z[index_at(layout, ld, 0, j)];
        double y = z[index_at(layout, ld, 1, j)];
        double v = z[index_at(layout, ld, 2, j)];
        double l = (double)w[j] / scale;
        double r0 = (1. - l) * x + 0.1 * y;
        double r1 = 0.1 * x + (2. - l) * y + 0.2 * v;
        double r2 = 0.2 * y + (4. - l) * v;
        CHECK(fabs(x*x + y*y + v*v - 1.) < 1e-5);
        CHECK(fabs(r0) + fabs(r1) + fabs(r2) < 1e-5);
    }
}

static void scaled_tridiagonal(const char *mode, int layout, int fortran)
{
    tridiagonal(mode, layout, fortran, 1e-32f);
    tridiagonal(mode, layout, fortran, 1e32f);
}

static void conjugate_vectors(const char *mode, int layout, int fortran)
{
    const lapack_int n = 2, ld = 2, lwork = 32;
    const double original[2][2] = {{-.4, -.4}, {1.3, .7}};
    double a[4], wr[2], wi[2], vl[4], vr[4], work[32];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            a[index_at(layout, ld, i, j)] = original[i][j];
    lapack_int info = -1;
    if (fortran)
        LAPACK_dgeev("V", "V", &n, a, &ld, wr, wi, vl, &ld, vr, &ld, work, &lwork, &info);
    else
        info = LAPACKE_dgeev(layout, 'V', 'V', n, a, ld, wr, wi, vl, ld, vr, ld);
    CHECK(info == 0 && wi[0] > 0 && wi[0] == -wi[1]);
    for (int left = 0; left < 2; ++left) {
        double *v = left ? vl : vr;
        double complex x[2];
        for (int i = 0; i < 2; ++i)
            x[i] = v[index_at(layout, ld, i, 0)] + I * v[index_at(layout, ld, i, 1)];
        double complex eig = wr[0] + (left ? -1 : 1) * I * wi[0];
        int dominant = cabs(x[0]) > cabs(x[1]) ? 0 : 1;
        CHECK(creal(x[dominant]) > 0 && cimag(x[dominant]) == 0);
        for (int i = 0; i < 2; ++i) {
            double complex residual = -eig * x[i];
            for (int j = 0; j < 2; ++j)
                residual += x[j] * (left ? original[j][i] : original[i][j]);
            NEAR(residual, 0);
        }
    }
}

int main(void)
{
    MODES(real_geev);
    MODES(scaled_tridiagonal);
    MODES(conjugate_vectors);
}
