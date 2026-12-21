/* Keep Bismuth's positive dominant-coordinate convention for Netlib GEEV. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef BISMUTH_ILP64
typedef int64_t blasint;
#else
typedef int32_t blasint;
#endif

#define GEEV_ARGS(T) const char *jobvl, const char *jobvr, const blasint *n, \
    T *a, const blasint *lda, T *wr, T *wi, T *vl, const blasint *ldvl, \
    T *vr, const blasint *ldvr, T *work, const blasint *lwork, blasint *info

#define WRAP_GEEV(P, T, ABS) \
    extern void bismuth_f2c_##P##geev_(GEEV_ARGS(T)); \
    static void P##normalize(blasint n, const T *wi, T *v, blasint ld) { \
        for (blasint j = 0; j < n; ++j) { \
            if (wi[j] < 0) continue; \
            T *real = v + j * ld; \
            T *imag = wi[j] > 0 && j + 1 < n ? real + ld : NULL; \
            T dominant = 0; \
            /* Netlib explicitly zeroes the imaginary part of a dominant row. */ \
            for (blasint i = 0; i < n; ++i) { \
                if ((!imag || imag[i] == 0) && ABS(real[i]) > ABS(dominant)) \
                    dominant = real[i]; \
            } \
            if (dominant < 0) { \
                for (blasint i = 0; i < n; ++i) real[i] = -real[i]; \
                if (imag) for (blasint i = 0; i < n; ++i) imag[i] = -imag[i]; \
            } \
        } \
    } \
    void P##geev_(GEEV_ARGS(T)) { \
        bismuth_f2c_##P##geev_(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, \
                              vr, ldvr, work, lwork, info); \
        if (*info != 0 || *lwork == -1) return; \
        if (*jobvl == 'V' || *jobvl == 'v') P##normalize(*n, wi, vl, *ldvl); \
        if (*jobvr == 'V' || *jobvr == 'v') P##normalize(*n, wi, vr, *ldvr); \
    }

WRAP_GEEV(s, float, fabsf)
WRAP_GEEV(d, double, fabs)
