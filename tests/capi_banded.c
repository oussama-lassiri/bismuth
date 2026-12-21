/* Usage: capi_banded /path/to/libbismuth.so /path/to/libopenblas.so */
#include "bismuth_level2_compact.h"
#include <assert.h>
#include <complex.h>
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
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

static void compare(const double _Complex *x, const double _Complex *y, int n) {
    for (int i = 0; i < n; ++i) {
        assert((isnan(creal(x[i])) && isnan(creal(y[i]))) ||
               cabs(x[i] - y[i]) < 1e-12 * fmax(1.0, cabs(y[i])));
    }
}

static void general(void) {
    const int m = 5, n = 3, kl = 2, ku = 1, ld = 5;
    const double _Complex x[] = {2, NAN, 5 + I, NAN, -1, NAN, 3 - 2*I, NAN, 1};
    const double _Complex alpha = 2 + 3*I, beta = 0;
    for (int order = 101; order <= 102; ++order) {
        double _Complex a[25];
        for (int k = 0; k < 25; ++k) a[k] = NAN;
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
            if (i - j > kl || j - i > ku) continue;
            const int index = order == 102 ? j * ld + ku + i - j : i * ld + kl + j - i;
            a[index] = (2 * i + j + 1) + (i - j)*I;
        }
        for (int trans = 111; trans <= 114; ++trans) {
            double _Complex yb[9], yo[9];
            for (int i = 0; i < 9; ++i) yb[i] = yo[i] = NAN;
            BOTH(cblas_zgbmv);
            b(order, trans, m, n, kl, ku, &alpha, a, ld, x, -2, &beta, yb, 2);
            o(order, trans, m, n, kl, ku, &alpha, a, ld, x, -2, &beta, yo, 2);
            compare(yb, yo, 9);
        }
    }
}

static void triangular(void) {
    const int n = 4, k = 1, ld = 3;
    const double _Complex x[] = {1+2*I, NAN, 3-I, NAN, 5, NAN, -7};
    for (int order = 101; order <= 102; ++order) for (int up = 121; up <= 122; ++up)
        for (int diag = 131; diag <= 132; ++diag) {
            double _Complex band[12], packed[10];
            for (int i = 0; i < 12; ++i) band[i] = NAN;
            int idx = 0, upper = (up == 121) == (order == 102);
            for (int col = 0; col < n; ++col) for (int row = 0; row < n; ++row) {
                if (upper ? row > col : row < col) continue;
                double _Complex val = row == col ? (diag == 132 ? NAN : 2 + row + I) : (row + col + 2)*I;
                packed[idx++] = val;
                if (abs(row - col) <= k) band[col * ld + (upper ? k : 0) + row - col] = val;
            }
            for (int trans = 111; trans <= 114; ++trans) {
                double _Complex yb[7], yo[7];
                memcpy(yb, x, sizeof x); memcpy(yo, x, sizeof x);
                {
                    BOTH(cblas_ztbmv);
                    b(order, up, trans, diag, n, k, band, ld, yb, -2);
                    o(order, up, trans, diag, n, k, band, ld, yo, -2);
                    compare(yb, yo, 7);
                }
                {
                    BOTH(cblas_ztbsv);
                    b(order, up, trans, diag, n, k, band, ld, yb, -2);
                    o(order, up, trans, diag, n, k, band, ld, yo, -2);
                    compare(yb, yo, 7);
                    compare(yb, x, 7);
                }
                {
                    BOTH(cblas_ztpmv);
                    b(order, up, trans, diag, n, packed, yb, -2);
                    o(order, up, trans, diag, n, packed, yo, -2);
                    compare(yb, yo, 7);
                }
                {
                    BOTH(cblas_ztpsv);
                    b(order, up, trans, diag, n, packed, yb, -2);
                    o(order, up, trans, diag, n, packed, yo, -2);
                    compare(yb, yo, 7);
                    compare(yb, x, 7);
                }
            }
        }
}

int main(int argc, char **argv) {
    assert(argc == 3);
    ours = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    openblas = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    assert(ours != NULL && openblas != NULL && ours != openblas);
    general();
    triangular();
}
