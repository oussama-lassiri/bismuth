#ifndef BISMUTH_BAND_LU_H
#define BISMUTH_BAND_LU_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
void sgbtrf_(const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, float *ab, const bismuth_int *ldab, bismuth_int *ipiv, bismuth_int *info);
void sgbtrs_(const char *trans, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, const float *ab, const bismuth_int *ldab, const bismuth_int *ipiv, float *b, const bismuth_int *ldb, bismuth_int *info);
void sgbsv_(const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, float *ab, const bismuth_int *ldab, bismuth_int *ipiv, float *b, const bismuth_int *ldb, bismuth_int *info);
void dgbtrf_(const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, double *ab, const bismuth_int *ldab, bismuth_int *ipiv, bismuth_int *info);
void dgbtrs_(const char *trans, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, const double *ab, const bismuth_int *ldab, const bismuth_int *ipiv, double *b, const bismuth_int *ldb, bismuth_int *info);
void dgbsv_(const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, double *ab, const bismuth_int *ldab, bismuth_int *ipiv, double *b, const bismuth_int *ldb, bismuth_int *info);
void cgbtrf_(const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, void *ab, const bismuth_int *ldab, bismuth_int *ipiv, bismuth_int *info);
void cgbtrs_(const char *trans, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, const void *ab, const bismuth_int *ldab, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void cgbsv_(const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, void *ab, const bismuth_int *ldab, bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void zgbtrf_(const bismuth_int *m, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, void *ab, const bismuth_int *ldab, bismuth_int *ipiv, bismuth_int *info);
void zgbtrs_(const char *trans, const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, const void *ab, const bismuth_int *ldab, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void zgbsv_(const bismuth_int *n, const bismuth_int *kl, const bismuth_int *ku, const bismuth_int *nrhs, void *ab, const bismuth_int *ldab, bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
#endif

#ifndef _LAPACKE_H_
bismuth_int LAPACKE_sgbtrf(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, float *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_sgbtrs(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const float *ab, bismuth_int ldab, const bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_sgbsv(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, float *ab, bismuth_int ldab, bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_sgbtrf_work(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, float *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_sgbtrs_work(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const float *ab, bismuth_int ldab, const bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_sgbsv_work(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, float *ab, bismuth_int ldab, bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_dgbtrf(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, double *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_dgbtrs(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const double *ab, bismuth_int ldab, const bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dgbsv(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, double *ab, bismuth_int ldab, bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dgbtrf_work(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, double *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_dgbtrs_work(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const double *ab, bismuth_int ldab, const bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dgbsv_work(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, double *ab, bismuth_int ldab, bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_cgbtrf(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, void *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_cgbtrs(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const void *ab, bismuth_int ldab, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_cgbsv(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, void *ab, bismuth_int ldab, bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_cgbtrf_work(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, void *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_cgbtrs_work(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const void *ab, bismuth_int ldab, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_cgbsv_work(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, void *ab, bismuth_int ldab, bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgbtrf(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, void *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_zgbtrs(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const void *ab, bismuth_int ldab, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgbsv(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, void *ab, bismuth_int ldab, bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgbtrf_work(int layout, bismuth_int m, bismuth_int n, bismuth_int kl, bismuth_int ku, void *ab, bismuth_int ldab, bismuth_int *ipiv);
bismuth_int LAPACKE_zgbtrs_work(int layout, char trans, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, const void *ab, bismuth_int ldab, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgbsv_work(int layout, bismuth_int n, bismuth_int kl, bismuth_int ku, bismuth_int nrhs, void *ab, bismuth_int ldab, bismuth_int *ipiv, void *b, bismuth_int ldb);
#endif

#ifdef __cplusplus
}
#endif
#endif
