#ifndef BISMUTH_LEVEL2_COMPACT_H
#define BISMUTH_LEVEL2_COMPACT_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef CBLAS_H
void cblas_sgbmv(int order, int trans, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, float alpha, const float *a, bismuth_int lda, const float *x, bismuth_int incx, float beta, float *y, bismuth_int incy);
void cblas_stbmv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const float *a, bismuth_int lda, float *x, bismuth_int incx);
void cblas_stbsv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const float *a, bismuth_int lda, float *x, bismuth_int incx);
void cblas_stpmv(int order, int uplo, int trans, int diag, bismuth_int n, const float *a, float *x, bismuth_int incx);
void cblas_stpsv(int order, int uplo, int trans, int diag, bismuth_int n, const float *a, float *x, bismuth_int incx);
void cblas_dgbmv(int order, int trans, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, double alpha, const double *a, bismuth_int lda, const double *x, bismuth_int incx, double beta, double *y, bismuth_int incy);
void cblas_dtbmv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const double *a, bismuth_int lda, double *x, bismuth_int incx);
void cblas_dtbsv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const double *a, bismuth_int lda, double *x, bismuth_int incx);
void cblas_dtpmv(int order, int uplo, int trans, int diag, bismuth_int n, const double *a, double *x, bismuth_int incx);
void cblas_dtpsv(int order, int uplo, int trans, int diag, bismuth_int n, const double *a, double *x, bismuth_int incx);
void cblas_cgbmv(int order, int trans, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_ctbmv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_ctbsv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_ctpmv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, void *x, bismuth_int incx);
void cblas_ctpsv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, void *x, bismuth_int incx);
void cblas_zgbmv(int order, int trans, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_ztbmv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_ztbsv(int order, int uplo, int trans, int diag, bismuth_int n, bismuth_int k, const void *a, bismuth_int lda, void *x, bismuth_int incx);
void cblas_ztpmv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, void *x, bismuth_int incx);
void cblas_ztpsv(int order, int uplo, int trans, int diag, bismuth_int n, const void *a, void *x, bismuth_int incx);
#endif

void sgbmv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const float *alpha, const float *a, const bismuth_int *lda, const float *x, const bismuth_int *incx, const float *beta, float *y, const bismuth_int *incy);
void stbmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const float *a, const bismuth_int *lda, float *x, const bismuth_int *incx);
void stbsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const float *a, const bismuth_int *lda, float *x, const bismuth_int *incx);
void stpmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const float *a, float *x, const bismuth_int *incx);
void stpsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const float *a, float *x, const bismuth_int *incx);
void dgbmv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const double *alpha, const double *a, const bismuth_int *lda, const double *x, const bismuth_int *incx, const double *beta, double *y, const bismuth_int *incy);
void dtbmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const double *a, const bismuth_int *lda, double *x, const bismuth_int *incx);
void dtbsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const double *a, const bismuth_int *lda, double *x, const bismuth_int *incx);
void dtpmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const double *a, double *x, const bismuth_int *incx);
void dtpsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const double *a, double *x, const bismuth_int *incx);
void cgbmv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void ctbmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void ctbsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void ctpmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, void *x, const bismuth_int *incx);
void ctpsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, void *x, const bismuth_int *incx);
void zgbmv_(const char *trans, const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void ztbmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void ztbsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const bismuth_int *k, const void *a, const bismuth_int *lda, void *x, const bismuth_int *incx);
void ztpmv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, void *x, const bismuth_int *incx);
void ztpsv_(const char *uplo, const char *trans, const char *diag, const bismuth_int *n, const void *a, void *x, const bismuth_int *incx);

#ifdef __cplusplus
}
#endif
#endif
