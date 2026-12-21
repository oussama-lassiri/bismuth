/* Bridge f2c's result-pointer ABI to the GNU Fortran/SysV complex return ABI. */
#include <complex.h>
#include <stdint.h>

#ifdef BISMUTH_ILP64
typedef int64_t blasint;
#else
typedef int32_t blasint;
#endif

#define LATM_ARGS(T, R) \
    blasint *kl, blasint *ku, blasint *idist, blasint *iseed, T *d, \
    blasint *igrade, T *dl, T *dr, blasint *ipvtng, blasint *iwork, R *sparse

#define LATM_PASS kl, ku, idist, iseed, d, igrade, dl, dr, ipvtng, iwork, sparse
#define INDICES blasint *m, blasint *n, blasint *i, blasint *j

#define COMPLEX_RETURN(P, R, T) \
    extern void bismuth_f2c_##P##ladiv_(T *out, T *x, T *y); \
    extern void bismuth_f2c_##P##latm2_(T *out, INDICES, LATM_ARGS(T, R)); \
    extern void bismuth_f2c_##P##latm3_(T *out, INDICES, blasint *isub, \
                                       blasint *jsub, LATM_ARGS(T, R)); \
    T P##ladiv_(T *x, T *y) { \
        T out; \
        bismuth_f2c_##P##ladiv_(&out, x, y); \
        return out; \
    } \
    T P##latm2_(INDICES, LATM_ARGS(T, R)) { \
        T out; \
        bismuth_f2c_##P##latm2_(&out, m, n, i, j, LATM_PASS); \
        return out; \
    } \
    T P##latm3_(INDICES, blasint *isub, blasint *jsub, LATM_ARGS(T, R)) { \
        T out; \
        bismuth_f2c_##P##latm3_(&out, m, n, i, j, isub, jsub, LATM_PASS); \
        return out; \
    }

COMPLEX_RETURN(c, float, float complex)
COMPLEX_RETURN(z, double, double complex)

#define DOT_ADAPTER(P, R) \
    extern void cblas_##P##dotc_sub(blasint n, const R (*x)[2], blasint incx, \
                                    const R (*y)[2], blasint incy, R (*out)[2]); \
    void bismuth_f2c_##P##dotc_(R (*out)[2], const blasint *n, \
                               const R (*x)[2], const blasint *incx, \
                               const R (*y)[2], const blasint *incy) { \
        cblas_##P##dotc_sub(*n, x, *incx, y, *incy, out); \
    }

DOT_ADAPTER(c, float)
DOT_ADAPTER(z, double)
