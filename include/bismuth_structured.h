#ifndef BISMUTH_STRUCTURED_H
#define BISMUTH_STRUCTURED_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif
#ifndef CBLAS_H
void cblas_ssymv(int order, int uplo, bismuth_int n, float alpha, const float *a, bismuth_int lda, const float *x, bismuth_int incx, float beta, float *y, bismuth_int incy);
void cblas_sspmv(int order, int uplo, bismuth_int n, float alpha, const float *a, const float *x, bismuth_int incx, float beta, float *y, bismuth_int incy);
void cblas_ssbmv(int order, int uplo, bismuth_int n, bismuth_int k, float alpha, const float *a, bismuth_int lda, const float *x, bismuth_int incx, float beta, float *y, bismuth_int incy);
void cblas_ssyr(int order, int uplo, bismuth_int n, float alpha, const float *x, bismuth_int incx, float *a, bismuth_int lda);
void cblas_sspr(int order, int uplo, bismuth_int n, float alpha, const float *x, bismuth_int incx, float *a);
void cblas_ssyr2(int order, int uplo, bismuth_int n, float alpha, const float *x, bismuth_int incx, const float *y, bismuth_int incy, float *a, bismuth_int lda);
void cblas_sspr2(int order, int uplo, bismuth_int n, float alpha, const float *x, bismuth_int incx, const float *y, bismuth_int incy, float *a);
void cblas_dsymv(int order, int uplo, bismuth_int n, double alpha, const double *a, bismuth_int lda, const double *x, bismuth_int incx, double beta, double *y, bismuth_int incy);
void cblas_dspmv(int order, int uplo, bismuth_int n, double alpha, const double *a, const double *x, bismuth_int incx, double beta, double *y, bismuth_int incy);
void cblas_dsbmv(int order, int uplo, bismuth_int n, bismuth_int k, double alpha, const double *a, bismuth_int lda, const double *x, bismuth_int incx, double beta, double *y, bismuth_int incy);
void cblas_dsyr(int order, int uplo, bismuth_int n, double alpha, const double *x, bismuth_int incx, double *a, bismuth_int lda);
void cblas_dspr(int order, int uplo, bismuth_int n, double alpha, const double *x, bismuth_int incx, double *a);
void cblas_dsyr2(int order, int uplo, bismuth_int n, double alpha, const double *x, bismuth_int incx, const double *y, bismuth_int incy, double *a, bismuth_int lda);
void cblas_dspr2(int order, int uplo, bismuth_int n, double alpha, const double *x, bismuth_int incx, const double *y, bismuth_int incy, double *a);
void cblas_chemv(int order, int uplo, bismuth_int n, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_chpmv(int order, int uplo, bismuth_int n, const void *alpha, const void *a, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_chbmv(int order, int uplo, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_cher(int order, int uplo, bismuth_int n, float alpha, const void *x, bismuth_int incx, void *a, bismuth_int lda);
void cblas_chpr(int order, int uplo, bismuth_int n, float alpha, const void *x, bismuth_int incx, void *a);
void cblas_cher2(int order, int uplo, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a, bismuth_int lda);
void cblas_chpr2(int order, int uplo, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a);
void cblas_zhemv(int order, int uplo, bismuth_int n, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_zhpmv(int order, int uplo, bismuth_int n, const void *alpha, const void *a, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_zhbmv(int order, int uplo, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, const void *x, bismuth_int incx, const void *beta, void *y, bismuth_int incy);
void cblas_zher(int order, int uplo, bismuth_int n, double alpha, const void *x, bismuth_int incx, void *a, bismuth_int lda);
void cblas_zhpr(int order, int uplo, bismuth_int n, double alpha, const void *x, bismuth_int incx, void *a);
void cblas_zher2(int order, int uplo, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a, bismuth_int lda);
void cblas_zhpr2(int order, int uplo, bismuth_int n, const void *alpha, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *a);
#endif
void ssymv_(const char *uplo, const bismuth_int *n, const float *alpha, const float *a, const bismuth_int *lda, const float *x, const bismuth_int *incx, const float *beta, float *y, const bismuth_int *incy);
void sspmv_(const char *uplo, const bismuth_int *n, const float *alpha, const float *a, const float *x, const bismuth_int *incx, const float *beta, float *y, const bismuth_int *incy);
void ssbmv_(const char *uplo, const bismuth_int *n, const bismuth_int *k, const float *alpha, const float *a, const bismuth_int *lda, const float *x, const bismuth_int *incx, const float *beta, float *y, const bismuth_int *incy);
void ssyr_(const char *uplo, const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *incx, float *a, const bismuth_int *lda);
void sspr_(const char *uplo, const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *incx, float *a);
void ssyr2_(const char *uplo, const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *incx, const float *y, const bismuth_int *incy, float *a, const bismuth_int *lda);
void sspr2_(const char *uplo, const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *incx, const float *y, const bismuth_int *incy, float *a);
void dsymv_(const char *uplo, const bismuth_int *n, const double *alpha, const double *a, const bismuth_int *lda, const double *x, const bismuth_int *incx, const double *beta, double *y, const bismuth_int *incy);
void dspmv_(const char *uplo, const bismuth_int *n, const double *alpha, const double *a, const double *x, const bismuth_int *incx, const double *beta, double *y, const bismuth_int *incy);
void dsbmv_(const char *uplo, const bismuth_int *n, const bismuth_int *k, const double *alpha, const double *a, const bismuth_int *lda, const double *x, const bismuth_int *incx, const double *beta, double *y, const bismuth_int *incy);
void dsyr_(const char *uplo, const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *incx, double *a, const bismuth_int *lda);
void dspr_(const char *uplo, const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *incx, double *a);
void dsyr2_(const char *uplo, const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *incx, const double *y, const bismuth_int *incy, double *a, const bismuth_int *lda);
void dspr2_(const char *uplo, const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *incx, const double *y, const bismuth_int *incy, double *a);
void chemv_(const char *uplo, const bismuth_int *n, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void chpmv_(const char *uplo, const bismuth_int *n, const void *alpha, const void *a, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void chbmv_(const char *uplo, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void cher_(const char *uplo, const bismuth_int *n, const float *alpha, const void *x, const bismuth_int *incx, void *a, const bismuth_int *lda);
void chpr_(const char *uplo, const bismuth_int *n, const float *alpha, const void *x, const bismuth_int *incx, void *a);
void cher2_(const char *uplo, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a, const bismuth_int *lda);
void chpr2_(const char *uplo, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a);
void zhemv_(const char *uplo, const bismuth_int *n, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void zhpmv_(const char *uplo, const bismuth_int *n, const void *alpha, const void *a, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void zhbmv_(const char *uplo, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const void *x, const bismuth_int *incx, const void *beta, void *y, const bismuth_int *incy);
void zher_(const char *uplo, const bismuth_int *n, const double *alpha, const void *x, const bismuth_int *incx, void *a, const bismuth_int *lda);
void zhpr_(const char *uplo, const bismuth_int *n, const double *alpha, const void *x, const bismuth_int *incx, void *a);
void zher2_(const char *uplo, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a, const bismuth_int *lda);
void zhpr2_(const char *uplo, const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy, void *a);
#ifdef __cplusplus
}
#endif
#endif
