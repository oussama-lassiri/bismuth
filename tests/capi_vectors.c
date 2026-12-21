/* Usage: capi_vectors /path/to/libbismuth.so /path/to/libopenblas.so */
#include "bismuth_level1.h"
#include "bismuth_level2.h"
#include <assert.h>
#include <complex.h>
#include <dlfcn.h>
#include <math.h>
#include <string.h>

static void *ours, *openblas;
static void *symbol(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    assert(p != NULL);
    return p;
}
#define BOTH(name) \
    __typeof__(&name) b = (__typeof__(&name))symbol(ours, #name), \
                     o = (__typeof__(&name))symbol(openblas, #name)

static int near(double a, double b) {
    return (isnan(a) && isnan(b)) || fabs(a - b) <= 1e-12 * fmax(1.0, fabs(b));
}
static void compare(const double *x, const double *y, size_t len) {
    for (size_t i = 0; i < len; ++i) assert(near(x[i], y[i]));
}

static void level1(void) {
    const double x[] = {2, -3, NAN, NAN, 5, 7};
    const double init[] = {4, 6, NAN, NAN, -1, 2};
    const int n = 2, ix = -2, iy = 2;
    const double al[] = {1, -3};
    double bz[6], oz[6];
    {
        BOTH(cblas_zdotc);
        assert(cabs(b(n, x, ix, init, iy) - o(n, x, ix, init, iy)) < 1e-12);
    }
    {
        BOTH(zdotu_);
        assert(cabs(b(&n, x, &ix, init, &iy) - o(&n, x, &ix, init, &iy)) < 1e-12);
    }
    {
        BOTH(zaxpy_);
        memcpy(bz, init, sizeof init); memcpy(oz, init, sizeof init);
        b(&n, al, x, &ix, bz, &iy); o(&n, al, x, &ix, oz, &iy);
        compare(bz, oz, 6);
    }
    {
        BOTH(cblas_dznrm2);
        const double huge[] = {1e308, 0, NAN, NAN, 1e308, 0};
        double norm = b(n, huge, iy);
        assert(isfinite(norm) && near(norm, o(n, huge, iy)));
        const double tiny[] = {1e-300, -1e-300};
        assert(fabs(b(1, tiny, 1) / o(1, tiny, 1) - 1.0) < 1e-12);
    }
    {
        BOTH(izamax_);
        assert(b(&n, x, &iy) == o(&n, x, &iy) && b(&n, x, &iy) == 2);
    }
}

static void level2(void) {
    const double a[] = {2, 1, 1, -3, NAN, NAN, 3, 0, 4, -1, NAN, NAN};
    const double x[] = {1, 3, NAN, NAN, -2, 2};
    const double alpha[] = {2, 1}, beta[] = {0, 0};
    double bi[6], oi[6];
    {
        BOTH(cblas_zgemv);
        for (int layout = 101; layout <= 102; ++layout) for (int trans = 111; trans <= 114; ++trans) {
            for (int i = 0; i < 6; ++i) bi[i] = oi[i] = NAN;
            b(layout, trans, 2, 2, alpha, a, 3, x, -2, beta, bi, 2);
            o(layout, trans, 2, 2, alpha, a, 3, x, -2, beta, oi, 2);
            compare(bi, oi, 6);
        }
        bi[0] = bi[4] = NAN;
        b(102, 111, 2, 2, beta, NULL, 3, NULL, 1, beta, bi, 2);
        assert(bi[0] == 0 && bi[4] == 0 && isnan(bi[2]));
    }
    {
        BOTH(cblas_zgerc);
        double ba[12], oa[12];
        for (int layout = 101; layout <= 102; ++layout) {
            memcpy(ba, a, sizeof a); memcpy(oa, a, sizeof a);
            b(layout, 2, 2, alpha, x, -2, x, 2, ba, 3);
            o(layout, 2, 2, alpha, x, -2, x, 2, oa, 3);
            compare(ba, oa, 12);
        }
    }
    for (int layout = 101; layout <= 102; ++layout)
        for (int uplo = 121; uplo <= 122; ++uplo)
            for (int trans = 111; trans <= 114; ++trans)
                for (int diag = 131; diag <= 132; ++diag) {
                    {
                        BOTH(cblas_ztrmv);
                        memcpy(bi, x, sizeof x); memcpy(oi, x, sizeof x);
                        b(layout, uplo, trans, diag, 2, a, 3, bi, -2);
                        o(layout, uplo, trans, diag, 2, a, 3, oi, -2);
                        compare(bi, oi, 6);
                    }
                    {
                        BOTH(cblas_ztrsv);
                        b(layout, uplo, trans, diag, 2, a, 3, bi, -2);
                        o(layout, uplo, trans, diag, 2, a, 3, oi, -2);
                        compare(bi, oi, 6);
                        compare(bi, x, 6);
                    }
                }
}

int main(int argc, char **argv) {
    assert(argc == 3);
    ours = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    openblas = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    assert(ours != NULL && openblas != NULL && ours != openblas);
    level1();
    level2();
}
