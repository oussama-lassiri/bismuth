#ifndef BISMUTH_LAPACKE_H
#define BISMUTH_LAPACKE_H

/* LAPACKE subset matching the selected Bismuth integer ABI. This header can be used without a LAPACK installation.
 * If using vendor-specific complex types, include the vendor lapacke.h first. */
#ifndef _LAPACKE_H_
#include "bismuth_int.h"

#ifndef LAPACK_ROW_MAJOR
#define LAPACK_ROW_MAJOR 101
#define LAPACK_COL_MAJOR 102
#endif
#ifndef LAPACK_WORK_MEMORY_ERROR
#define LAPACK_WORK_MEMORY_ERROR -1010
#define LAPACK_TRANSPOSE_MEMORY_ERROR -1011
#endif

#ifndef lapack_complex_float
#define lapack_complex_float float _Complex
#endif
#ifndef lapack_complex_double
#define lapack_complex_double double _Complex
#endif

#ifdef __cplusplus
extern "C" {
#endif

void LAPACKE_set_nancheck(int flag);
int LAPACKE_get_nancheck(void);

#define BISMUTH_LAPACKE_LU(P, T) \
    bismuth_int LAPACKE_##P##getrf(int layout, bismuth_int m, bismuth_int n, T *a, bismuth_int lda, bismuth_int *ipiv); \
    bismuth_int LAPACKE_##P##getrf_work(int layout, bismuth_int m, bismuth_int n, T *a, bismuth_int lda, bismuth_int *ipiv); \
    bismuth_int LAPACKE_##P##getrs(int layout, char trans, bismuth_int n, bismuth_int nrhs, const T *a, \
                              bismuth_int lda, const bismuth_int *ipiv, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##getrs_work(int layout, char trans, bismuth_int n, bismuth_int nrhs, const T *a, \
                                   bismuth_int lda, const bismuth_int *ipiv, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##getri(int layout, bismuth_int n, T *a, bismuth_int lda, const bismuth_int *ipiv); \
    bismuth_int LAPACKE_##P##getri_work(int layout, bismuth_int n, T *a, bismuth_int lda, const bismuth_int *ipiv, \
                                   T *work, bismuth_int lwork); \
    bismuth_int LAPACKE_##P##gesv(int layout, bismuth_int n, bismuth_int nrhs, T *a, bismuth_int lda, \
                             bismuth_int *ipiv, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##gesv_work(int layout, bismuth_int n, bismuth_int nrhs, T *a, bismuth_int lda, \
                                  bismuth_int *ipiv, T *b, bismuth_int ldb);

#define BISMUTH_LAPACKE_POT(P, T) \
    bismuth_int LAPACKE_##P##potrf(int layout, char uplo, bismuth_int n, T *a, bismuth_int lda); \
    bismuth_int LAPACKE_##P##potrf_work(int layout, char uplo, bismuth_int n, T *a, bismuth_int lda); \
    bismuth_int LAPACKE_##P##potri(int layout, char uplo, bismuth_int n, T *a, bismuth_int lda); \
    bismuth_int LAPACKE_##P##potri_work(int layout, char uplo, bismuth_int n, T *a, bismuth_int lda); \
    bismuth_int LAPACKE_##P##potrs(int layout, char uplo, bismuth_int n, bismuth_int nrhs, const T *a, \
                              bismuth_int lda, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##potrs_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs, const T *a, \
                                   bismuth_int lda, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##posv(int layout, char uplo, bismuth_int n, bismuth_int nrhs, T *a, \
                             bismuth_int lda, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##posv_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs, T *a, \
                                  bismuth_int lda, T *b, bismuth_int ldb);

BISMUTH_LAPACKE_LU(s, float)
BISMUTH_LAPACKE_LU(d, double)
BISMUTH_LAPACKE_LU(c, lapack_complex_float)
BISMUTH_LAPACKE_LU(z, lapack_complex_double)
BISMUTH_LAPACKE_POT(s, float)
BISMUTH_LAPACKE_POT(d, double)
BISMUTH_LAPACKE_POT(c, lapack_complex_float)
BISMUTH_LAPACKE_POT(z, lapack_complex_double)

#define BISMUTH_LAPACKE_ORTH(P, T, FORM) \
    bismuth_int LAPACKE_##P##geqrf(int order, bismuth_int m, bismuth_int n, T *a, bismuth_int lda, T *tau); \
    bismuth_int LAPACKE_##P##geqrf_work(int order, bismuth_int m, bismuth_int n, T *a, bismuth_int lda, \
                                      T *tau, T *work, bismuth_int lwork); \
    bismuth_int LAPACKE_##P##gelqf(int order, bismuth_int m, bismuth_int n, T *a, bismuth_int lda, T *tau); \
    bismuth_int LAPACKE_##P##gelqf_work(int order, bismuth_int m, bismuth_int n, T *a, bismuth_int lda, \
                                      T *tau, T *work, bismuth_int lwork); \
    bismuth_int LAPACKE_##P##FORM##qr(int order, bismuth_int m, bismuth_int n, bismuth_int k, \
                                      T *a, bismuth_int lda, const T *tau); \
    bismuth_int LAPACKE_##P##FORM##qr_work(int order, bismuth_int m, bismuth_int n, bismuth_int k, \
                                          T *a, bismuth_int lda, const T *tau, T *work, bismuth_int lwork); \
    bismuth_int LAPACKE_##P##FORM##lq(int order, bismuth_int m, bismuth_int n, bismuth_int k, \
                                      T *a, bismuth_int lda, const T *tau); \
    bismuth_int LAPACKE_##P##FORM##lq_work(int order, bismuth_int m, bismuth_int n, bismuth_int k, \
                                          T *a, bismuth_int lda, const T *tau, T *work, bismuth_int lwork); \
    bismuth_int LAPACKE_##P##gels(int order, char trans, bismuth_int m, bismuth_int n, bismuth_int nrhs, \
                                 T *a, bismuth_int lda, T *b, bismuth_int ldb); \
    bismuth_int LAPACKE_##P##gels_work(int order, char trans, bismuth_int m, bismuth_int n, bismuth_int nrhs, \
                                      T *a, bismuth_int lda, T *b, bismuth_int ldb, T *work, bismuth_int lwork);

BISMUTH_LAPACKE_ORTH(s, float, org)
BISMUTH_LAPACKE_ORTH(d, double, org)
BISMUTH_LAPACKE_ORTH(c, lapack_complex_float, ung)
BISMUTH_LAPACKE_ORTH(z, lapack_complex_double, ung)

#undef BISMUTH_LAPACKE_ORTH
#undef BISMUTH_LAPACKE_LU
#undef BISMUTH_LAPACKE_POT

#ifdef __cplusplus
}
#endif
#endif
#endif
