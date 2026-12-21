/* Compile with -DBISMUTH_ILP64 for the candidate's 64-bit Fortran integers.
 * Usage: abi_extended candidate.so [LP64-openblas.so]
 */
#include <assert.h>
#include <complex.h>
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef long double qreal;
typedef long double complex xcomplex;

static void *symbol(void *library, const char *name) {
    void *address = dlsym(library, name);
    if (!address) fprintf(stderr, "%s\n", dlerror());
    assert(address);
    return address;
}

#define RUN_TEST(LIB, INT) do {                                                                 \
    INT n = 2, one = 1, step = -1;                                                              \
    qreal (*qdot)(INT *, qreal *, INT *, qreal *, INT *) = symbol(LIB, "qdot_");                \
    xcomplex (*xdot)(INT *, xcomplex *, INT *, xcomplex *, INT *) =                             \
        symbol(LIB, "xdotc_");                                                                  \
    xcomplex (*xdotu)(INT *, xcomplex *, INT *, xcomplex *, INT *) =                            \
        symbol(LIB, "xdotu_");                                                                  \
    INT (*ixamax)(INT *, xcomplex *, INT *) = symbol(LIB, "ixamax_");                           \
    qreal (*qxsum)(INT *, xcomplex *, INT *) = symbol(LIB, "qxsum_");                           \
    void (*qgemm)(char *, char *, INT *, INT *, INT *, qreal *, qreal *,                        \
                   INT *, qreal *, INT *, qreal *, qreal *, INT *, size_t, size_t) =            \
        symbol(LIB, "qgemm_");                                                                  \
    void (*xgemm)(char *, char *, INT *, INT *, INT *, xcomplex *, xcomplex *,                  \
                   INT *, xcomplex *, INT *, xcomplex *, xcomplex *, INT *, size_t, size_t) =   \
        symbol(LIB, "xgemm_");                                                                  \
    void (*xherk)(char *, char *, INT *, INT *, qreal *, xcomplex *,                            \
                   INT *, qreal *, xcomplex *, INT *, size_t, size_t) =                         \
        symbol(LIB, "xherk_");                                                                  \
    qreal a[] = {1 + delta, -1}, b[] = {1, 1}, scale = 1, zero = 0, c;                          \
    xcomplex x[] = {CMPLXL(1 + delta, 2), CMPLXL(-1, 3)};                                       \
    xcomplex y[] = {CMPLXL(1, 0), CMPLXL(1, 0)};                                                \
    xcomplex xs = 1, xz = 0, xc;                                                                \
    assert(qdot(&n, a, &step, b, &one) == delta);                                               \
    assert(xdot(&n, x, &step, y, &one) == CMPLXL(delta, -5));                                   \
    assert(xdotu(&n, x, &step, y, &one) == CMPLXL(delta, 5));                                   \
    assert(ixamax(&n, x, &one) == 2 && qxsum(&n, x, &one) == 5 + delta);                        \
    qgemm("N", "N", &one, &one, &n, &scale, a, &one, b, &n, &zero, &c, &one, 1, 1);             \
    assert(c == delta);                                                                         \
    xgemm("R", "N", &one, &one, &n, &xs, x, &one, y, &n, &xz, &xc, &one, 1, 1);                 \
    assert(xc == CMPLXL(delta, -5));                                                            \
    xherk("U", "N", &one, &one, &scale, x, &one, &zero, &xc, &one, 1, 1);                       \
    assert(xc == 5 + 2 * delta);                                                                \
    void (*xqrot)(INT *, xcomplex *, INT *, xcomplex *, INT *, qreal *, qreal *) =              \
        symbol(LIB, "xqrot_");                                                                  \
    xqrot(&n, x, &one, y, &one, &zero, &scale);                                                 \
    assert(x[0] == 1 && x[1] == 1);                                                             \
    assert(y[0] == CMPLXL(-1 - delta, -2) && y[1] == CMPLXL(1, -3));                            \
    float cf = -3; double df = -5;                                                              \
    float (*smax)(INT *, float *, INT *) = symbol(LIB, "smax_");                                \
    double (*dmin)(INT *, double *, INT *) = symbol(LIB, "dmin_");                              \
    assert(smax(&one, &cf, &one) == -3 && dmin(&one, &df, &one) == -5);                         \
} while (0)

static void scalar(void *lib) {
    qreal (*lamch)(const char *) = symbol(lib, "qlamch_");
    qreal (*cabs1)(const xcomplex *) = symbol(lib, "qcabs1_");
    void (*rotg)(qreal *, qreal *, qreal *, qreal *) = symbol(lib, "qrotg_");
    void (*xrotg)(xcomplex *, xcomplex *, qreal *, xcomplex *) =
        symbol(lib, "xrotg_");
    assert(lamch("E") == LDBL_EPSILON / 2 && lamch("O") == LDBL_MAX);
    xcomplex large = CMPLXL(0x1p4000L, -0x1p3999L);
    assert(cabs1(&large) == 0x1.8p4000L);
    qreal a = 3, b = 4, c, s;
    rotg(&a, &b, &c, &s);
    assert(a == 5 && fabsl(c - 0.6L) <= LDBL_EPSILON);
    assert(fabsl(s - 0.8L) <= LDBL_EPSILON);
    xcomplex x = 1 + I, y = 2 - I, z;
    xrotg(&x, &y, &c, &z);
    assert(fabsl(c * c + creall(z * conjl(z)) - 1) <= 8 * LDBL_EPSILON);
    assert(cabsl(c * y - conjl(z) * (1 + I)) <= 8 * LDBL_EPSILON);
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s candidate.so [LP64-openblas.so]\n", argv[0]);
        return 2;
    }
    const qreal delta = 0x1p-58L; /* Representable in x87, lost in binary64. */
    void *candidate = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!candidate) fprintf(stderr, "%s\n", dlerror());
    assert(candidate);
#ifdef BISMUTH_ILP64
    RUN_TEST(candidate, int64_t);
    /* Reads all eight bytes, not just the low word. */
    int64_t n = INT64_C(-4294967295), inc = 1;
    qreal x = 2;
    qreal (*qdot)(int64_t *, qreal *, int64_t *, qreal *, int64_t *) =
        symbol(candidate, "qdot_");
    assert(qdot(&n, &x, &inc, &x, &inc) == 0);
#else
    RUN_TEST(candidate, int32_t);
#endif
    scalar(candidate);
    if (argc == 3) {
        void *vendor = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
        if (!vendor) fprintf(stderr, "%s\n", dlerror());
        assert(vendor);
        RUN_TEST(vendor, int32_t);
        dlclose(vendor);
    }
    dlclose(candidate);
    return 0;
}
