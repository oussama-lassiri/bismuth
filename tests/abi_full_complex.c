#include "abi_full.h"

extern float complex cladiv_(const float complex *, const float complex *);
extern double complex zladiv_(const double complex *, const double complex *);
extern float complex clatm2_(lapack_int *, lapack_int *, lapack_int *, lapack_int *,
                             lapack_int *, lapack_int *, lapack_int *, lapack_int *,
                             float complex *, lapack_int *, float complex *, float complex *,
                             lapack_int *, lapack_int *, float *);
extern double complex zlatm3_(lapack_int *, lapack_int *, lapack_int *, lapack_int *,
                              lapack_int *, lapack_int *, lapack_int *, lapack_int *,
                              lapack_int *, lapack_int *, double complex *, lapack_int *,
                              double complex *, double complex *, lapack_int *, lapack_int *,
                              double *);

static void native_complex_returns(void)
{
    const char *mode = "GNU native complex return ABI";
    float complex cx = 3.f + 4.f * I, cy = 2.f - I;
    double complex zx = 3. + 4. * I, zy = 2. - I;
    CHECK(cabsf(cladiv_(&cx, &cy) - cx/cy) < 1e-6f);
    NEAR(zladiv_(&zx, &zy), zx/zy);
    lapack_int one = 1, zero = 0, iw = 1, seed[] = {1, 2, 3, 5}, isub = 0, jsub = 0;
    float csparse = 0;
    double zsparse = 0;
    CHECK(clatm2_(&one, &one, &one, &one, &zero, &zero, &one, seed, &cx,
                  &zero, &cx, &cy, &zero, &iw, &csparse) == cx);
    CHECK(zlatm3_(&one, &one, &one, &one, &isub, &jsub, &zero, &zero, &one,
                  seed, &zx, &zero, &zx, &zy, &zero, &iw, &zsparse) == zx);
    CHECK(isub == 1 && jsub == 1);
}

static void hermitian_generator(const char *mode, int layout, int fortran)
{
    const lapack_int n = 4, k = 3, ld = 6;
    lapack_int s[4] = {1, 2, 3, 5}, z[4] = {1, 2, 3, 5};
    float sd[] = {1., 2., 3., 4.}, sw[4];
    double zd[] = {1., 2., 3., 4.}, zw[4];
    lapack_complex_float sa[CAP], scwork[8];
    lapack_complex_double za[CAP], zcwork[8];
    FILL(sa);
    FILL(za);

    lapack_int info = -1, sinfo = -1;
    if (fortran) {
        LAPACK_claghe(&n, &k, sd, sa, &ld, s, scwork, &sinfo);
        LAPACK_zlaghe(&n, &k, zd, za, &ld, z, zcwork, &info);
    } else {
        sinfo = LAPACKE_claghe(layout, n, k, sd, sa, ld, s);
        info = LAPACKE_zlaghe(layout, n, k, zd, za, ld, z);
    }
    CHECK(info == 0 && sinfo == 0);
    PADDING(sa, ld, n, n);
    PADDING(za, ld, n, n);
    CHECK(LAPACKE_cheev(layout, 'N', 'L', n, sa, ld, sw) == 0);
    CHECK(LAPACKE_zheev(layout, 'N', 'L', n, za, ld, zw) == 0);
    for (int i = 0; i < n; ++i) {
        CHECK(fabsf(sw[i] - sd[i]) < 1e-4f);
        NEAR(zw[i], zd[i]);
    }
}

int main(void)
{
    native_complex_returns();
    MODES(hermitian_generator);
}
