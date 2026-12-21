#ifndef BISMUTH_GEMM_EXTENSIONS_H
#define BISMUTH_GEMM_EXTENSIONS_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Strides count underlying real scalars, including in interleaved complex arrays. */
#ifndef CBLAS_H
void cblas_sgemm_batch(int order, const int *ta, const int *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const float *alpha, const float **a, const bismuth_int *lda, const float **b, const bismuth_int *ldb, const float *beta, float **c, const bismuth_int *ldc, bismuth_int group_count, const bismuth_int *group_size);
void cblas_sgemm_batch_strided(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, float alpha, const float *a, bismuth_int lda, bismuth_int stridea, const float *b, bismuth_int ldb, bismuth_int strideb, float beta, float *c, bismuth_int ldc, bismuth_int stridec, bismuth_int count);
void cblas_dgemm_batch(int order, const int *ta, const int *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const double *alpha, const double **a, const bismuth_int *lda, const double **b, const bismuth_int *ldb, const double *beta, double **c, const bismuth_int *ldc, bismuth_int group_count, const bismuth_int *group_size);
void cblas_dgemm_batch_strided(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, double alpha, const double *a, bismuth_int lda, bismuth_int stridea, const double *b, bismuth_int ldb, bismuth_int strideb, double beta, double *c, bismuth_int ldc, bismuth_int stridec, bismuth_int count);
void cblas_cgemm_batch(int order, const int *ta, const int *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void **a, const bismuth_int *lda, const void **b, const bismuth_int *ldb, const void *beta, void **c, const bismuth_int *ldc, bismuth_int group_count, const bismuth_int *group_size);
void cblas_cgemm_batch_strided(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, bismuth_int stridea, const void *b, bismuth_int ldb, bismuth_int strideb, const void *beta, void *c, bismuth_int ldc, bismuth_int stridec, bismuth_int count);
void cblas_cgemm3m(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, const void *b, bismuth_int ldb, const void *beta, void *c, bismuth_int ldc);
void cblas_zgemm_batch(int order, const int *ta, const int *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void **a, const bismuth_int *lda, const void **b, const bismuth_int *ldb, const void *beta, void **c, const bismuth_int *ldc, bismuth_int group_count, const bismuth_int *group_size);
void cblas_zgemm_batch_strided(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, bismuth_int stridea, const void *b, bismuth_int ldb, bismuth_int strideb, const void *beta, void *c, bismuth_int ldc, bismuth_int stridec, bismuth_int count);
void cblas_zgemm3m(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, const void *b, bismuth_int ldb, const void *beta, void *c, bismuth_int ldc);
#endif

void sgemm_batch_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const float *alpha, const float **a, const bismuth_int *lda, const float **b, const bismuth_int *ldb, const float *beta, float **c, const bismuth_int *ldc, const bismuth_int *group_count, const bismuth_int *group_size);
void sgemm_batch_strided_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const float *alpha, const float *a, const bismuth_int *lda, const bismuth_int *stridea, const float *b, const bismuth_int *ldb, const bismuth_int *strideb, const float *beta, float *c, const bismuth_int *ldc, const bismuth_int *stridec, const bismuth_int *count);
void dgemm_batch_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const double *alpha, const double **a, const bismuth_int *lda, const double **b, const bismuth_int *ldb, const double *beta, double **c, const bismuth_int *ldc, const bismuth_int *group_count, const bismuth_int *group_size);
void dgemm_batch_strided_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const double *alpha, const double *a, const bismuth_int *lda, const bismuth_int *stridea, const double *b, const bismuth_int *ldb, const bismuth_int *strideb, const double *beta, double *c, const bismuth_int *ldc, const bismuth_int *stridec, const bismuth_int *count);
void cgemm_batch_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void **a, const bismuth_int *lda, const void **b, const bismuth_int *ldb, const void *beta, void **c, const bismuth_int *ldc, const bismuth_int *group_count, const bismuth_int *group_size);
void cgemm_batch_strided_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const bismuth_int *stridea, const void *b, const bismuth_int *ldb, const bismuth_int *strideb, const void *beta, void *c, const bismuth_int *ldc, const bismuth_int *stridec, const bismuth_int *count);
void cgemm3m_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const void *b, const bismuth_int *ldb, const void *beta, void *c, const bismuth_int *ldc);
void zgemm_batch_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void **a, const bismuth_int *lda, const void **b, const bismuth_int *ldb, const void *beta, void **c, const bismuth_int *ldc, const bismuth_int *group_count, const bismuth_int *group_size);
void zgemm_batch_strided_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const bismuth_int *stridea, const void *b, const bismuth_int *ldb, const bismuth_int *strideb, const void *beta, void *c, const bismuth_int *ldc, const bismuth_int *stridec, const bismuth_int *count);
void zgemm3m_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const void *b, const bismuth_int *ldb, const void *beta, void *c, const bismuth_int *ldc);

#ifdef __cplusplus
}
#endif
#endif
