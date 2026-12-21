#ifndef BISMUTH_ORTHOGONAL_H
#define BISMUTH_ORTHOGONAL_H

#include "bismuth_int.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Complex operands are interleaved pairs of the corresponding real type. */
#define BISMUTH_ORTHOGONAL_DECLARE(P, T, FORM) \
    void P##geqrf_(const bismuth_int *m, const bismuth_int *n, T *a, const bismuth_int *lda, \
                   T *tau, T *work, const bismuth_int *lwork, bismuth_int *info); \
    void P##gelqf_(const bismuth_int *m, const bismuth_int *n, T *a, const bismuth_int *lda, \
                   T *tau, T *work, const bismuth_int *lwork, bismuth_int *info); \
    void P##FORM##qr_(const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, T *a, \
                       const bismuth_int *lda, const T *tau, T *work, const bismuth_int *lwork, bismuth_int *info); \
    void P##FORM##lq_(const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, T *a, \
                       const bismuth_int *lda, const T *tau, T *work, const bismuth_int *lwork, bismuth_int *info); \
    void P##gels_(const char *trans, const bismuth_int *m, const bismuth_int *n, const bismuth_int *nrhs, \
                  T *a, const bismuth_int *lda, T *b, const bismuth_int *ldb, T *work, \
                  const bismuth_int *lwork, bismuth_int *info);

BISMUTH_ORTHOGONAL_DECLARE(s, float, org)
BISMUTH_ORTHOGONAL_DECLARE(d, double, org)
BISMUTH_ORTHOGONAL_DECLARE(c, void, ung)
BISMUTH_ORTHOGONAL_DECLARE(z, void, ung)

#undef BISMUTH_ORTHOGONAL_DECLARE

#ifdef __cplusplus
}
#endif

#endif
