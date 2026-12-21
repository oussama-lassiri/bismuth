#ifndef BISMUTH_SVD_H
#define BISMUTH_SVD_H

#include "bismuth_int.h"
#include "bismuth_lapacke.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
#define BISMUTH_REAL_GESVD(P, T) \
    void P##gesvd_(const char *jobu, const char *jobvt, const bismuth_int *m, const bismuth_int *n, \
                   T *a, const bismuth_int *lda, T *s, T *u, const bismuth_int *ldu, T *vt, \
                   const bismuth_int *ldvt, T *work, const bismuth_int *lwork, bismuth_int *info);
#define BISMUTH_COMPLEX_GESVD(P, R) \
    void P##gesvd_(const char *jobu, const char *jobvt, const bismuth_int *m, const bismuth_int *n, \
                   void *a, const bismuth_int *lda, R *s, void *u, const bismuth_int *ldu, void *vt, \
                   const bismuth_int *ldvt, void *work, const bismuth_int *lwork, R *rwork, bismuth_int *info);

BISMUTH_REAL_GESVD(s, float)
BISMUTH_REAL_GESVD(d, double)
BISMUTH_COMPLEX_GESVD(c, float)
BISMUTH_COMPLEX_GESVD(z, double)

#undef BISMUTH_REAL_GESVD
#undef BISMUTH_COMPLEX_GESVD
#endif

#ifndef _LAPACKE_H_
#define BISMUTH_LAPACKE_GESVD(P, T, R) \
    bismuth_int LAPACKE_##P##gesvd(int layout, char jobu, char jobvt, bismuth_int m, bismuth_int n, \
        T *a, bismuth_int lda, R *s, T *u, bismuth_int ldu, T *vt, bismuth_int ldvt, R *superb);
#define BISMUTH_LAPACKE_REAL_GESVD(P, T) \
    BISMUTH_LAPACKE_GESVD(P, T, T) \
    bismuth_int LAPACKE_##P##gesvd_work(int layout, char jobu, char jobvt, bismuth_int m, bismuth_int n, \
        T *a, bismuth_int lda, T *s, T *u, bismuth_int ldu, T *vt, bismuth_int ldvt, T *work, bismuth_int lwork);
#define BISMUTH_LAPACKE_COMPLEX_GESVD(P, T, R) \
    BISMUTH_LAPACKE_GESVD(P, T, R) \
    bismuth_int LAPACKE_##P##gesvd_work(int layout, char jobu, char jobvt, bismuth_int m, bismuth_int n, \
        T *a, bismuth_int lda, R *s, T *u, bismuth_int ldu, T *vt, bismuth_int ldvt, T *work, bismuth_int lwork, R *rwork);

BISMUTH_LAPACKE_REAL_GESVD(s, float)
BISMUTH_LAPACKE_REAL_GESVD(d, double)
BISMUTH_LAPACKE_COMPLEX_GESVD(c, lapack_complex_float, float)
BISMUTH_LAPACKE_COMPLEX_GESVD(z, lapack_complex_double, double)

#undef BISMUTH_LAPACKE_GESVD
#undef BISMUTH_LAPACKE_REAL_GESVD
#undef BISMUTH_LAPACKE_COMPLEX_GESVD
#endif

#ifdef __cplusplus
}
#endif

#endif
