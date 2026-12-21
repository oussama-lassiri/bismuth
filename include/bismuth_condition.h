#ifndef BISMUTH_CONDITION_H
#define BISMUTH_CONDITION_H

#include "bismuth_int.h"
#include "bismuth_lapacke.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
#define BISMUTH_CONDITION_FORTRAN(P, OP, T, R, W) \
    void P##OP##_(const char *opt, const bismuth_int *n, const T *a, const bismuth_int *lda, \
                  const R *anorm, R *rcond, T *work, W *aux, bismuth_int *info);
#define BISMUTH_CONDITION_FAMILY(P, T, R, W) \
    BISMUTH_CONDITION_FORTRAN(P, gecon, T, R, W) \
    BISMUTH_CONDITION_FORTRAN(P, pocon, T, R, W)

BISMUTH_CONDITION_FAMILY(s, float, float, bismuth_int)
BISMUTH_CONDITION_FAMILY(d, double, double, bismuth_int)
BISMUTH_CONDITION_FAMILY(c, void, float, float)
BISMUTH_CONDITION_FAMILY(z, void, double, double)

#undef BISMUTH_CONDITION_FAMILY
#undef BISMUTH_CONDITION_FORTRAN
#endif

#ifndef _LAPACKE_H_
#define BISMUTH_CONDITION_LAPACKE(P, OP, T, R, W) \
    bismuth_int LAPACKE_##P##OP(int layout, char opt, bismuth_int n, const T *a, bismuth_int lda, R anorm, R *rcond); \
    bismuth_int LAPACKE_##P##OP##_work(int layout, char opt, bismuth_int n, const T *a, bismuth_int lda, \
                                      R anorm, R *rcond, T *work, W *aux);
#define BISMUTH_CONDITION_FAMILY(P, T, R, W) \
    BISMUTH_CONDITION_LAPACKE(P, gecon, T, R, W) \
    BISMUTH_CONDITION_LAPACKE(P, pocon, T, R, W)

BISMUTH_CONDITION_FAMILY(s, float, float, bismuth_int)
BISMUTH_CONDITION_FAMILY(d, double, double, bismuth_int)
BISMUTH_CONDITION_FAMILY(c, lapack_complex_float, float, float)
BISMUTH_CONDITION_FAMILY(z, lapack_complex_double, double, double)

#undef BISMUTH_CONDITION_FAMILY
#undef BISMUTH_CONDITION_LAPACKE
#endif

#ifdef __cplusplus
}
#endif

#endif
