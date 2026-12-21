#ifndef BISMUTH_LEVEL2_H
#define BISMUTH_LEVEL2_H
#include <stddef.h>
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef CBLAS_H
void cblas_sgemv(int order, int trans, bismuth_int m, bismuth_int n, float alpha, const float *a, bismuth_int lda, const float *x, bismuth_int incx, float beta, float *y, bismuth_int incy);
void cblas_sger(int order, bismuth_int m, bismuth_int n, float alpha, const float *x, bismuth_int incx, const float *y, bismuth_int incy, float *a, bismuth_int lda);
void cblas_strsv(int order, int uplo, int trans, int diag, bismuth_int n, const float *a, bismuth_int lda, float *x, bismuth_int incx);
void cblas_strmv(int order, int uplo, int trans, int diag, bismuth_int n, const float *a, bismuth_int lda, float *x, bismuth_int incx);
void cblas_dgemv(int order, int trans, bismuth_int m, bismuth_int n, double alpha, const double *a, bismuth_int lda, const double *x, bismuth_int incx, double beta, double *y, bismuth_int incy);
void cblas_dger(int order, bismuth_int m, bismuth_int n, double alpha, const double *x, bismuth_int incx, const double *y, bismuth_int incy, double *a, bismuth_int lda);
void cblas_dtrsv(int order, int uplo, int trans, int diag, bismuth_int n, const double *a, bismuth_int lda, double *x, bismuth_int incx);
void cblas_dtrmv(int order, int uplo, int trans, int diag, bismuth_int n, const double *a, bismuth_int lda, double *x, bismuth_int incx);
void cblas_cgemv(int order, int trans, bismuth_int m, bismuth_int n, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_cgeru(int order, bismuth_int m, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a, bismuth_int lda);
void cblas_cgerc(int order, bismuth_int m, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a, bismuth_int lda);
void cblas_ctrsv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_ctrmv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_zgemv(int order, int trans, bismuth_int m, bismuth_int n, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_zgeru(int order, bismuth_int m, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a, bismuth_int lda);
void cblas_zgerc(int order, bismuth_int m, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a, bismuth_int lda);
void cblas_ztrsv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_ztrmv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, bismuth_int lda, void *x, bismuth_int incx);
#endif

void sgemv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const float *alpha, const float *a, const bismuth_int *lda, const float *x, const bismuth_int *incx, const float *beta, float *y, const bismuth_int *incy);
void sger_(const bismuth_int *m, const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *incx, const float *y, const bismuth_int *incy, float *a, const bismuth_int *lda);
void strsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const float *a, const bismuth_int *lda, float *x, const bismuth_int *incx);
void strmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const float *a, const bismuth_int *lda, float *x, const bismuth_int *incx);
void dgemv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const double *alpha, const double *a, const bismuth_int *lda, const double *x, const bismuth_int *incx, const double *beta, double *y, const bismuth_int *incy);
void dger_(const bismuth_int *m, const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *incx, const double *y, const bismuth_int *incy, double *a, const bismuth_int *lda);
void dtrsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const double *a, const bismuth_int *lda, double *x, const bismuth_int *incx);
void dtrmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const double *a, const bismuth_int *lda, double *x, const bismuth_int *incx);
void cgemv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void cgeru_(const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a, const bismuth_int *lda);
void cgerc_(const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a, const bismuth_int *lda);
void ctrsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void ctrmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void zgemv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void zgeru_(const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a, const bismuth_int *lda);
void zgerc_(const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a, const bismuth_int *lda);
void ztrsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void ztrmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);

#ifdef __cplusplus
}
#endif
#endif
