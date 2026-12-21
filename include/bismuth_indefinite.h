#ifndef BISMUTH_INDEFINITE_H
#define BISMUTH_INDEFINITE_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
void ssytrf_(const char *uplo, const bismuth_int *n, float *a, const bismuth_int *lda,
              bismuth_int *ipiv, float *work, const bismuth_int *lwork, bismuth_int *info);
void ssytrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const float *a,
              const bismuth_int *lda, const bismuth_int *ipiv, float *b, const bismuth_int *ldb, bismuth_int *info);
void ssysv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, float *a, const bismuth_int *lda,
             bismuth_int *ipiv, float *b, const bismuth_int *ldb, float *work, const bismuth_int *lwork, bismuth_int *info);
void dsytrf_(const char *uplo, const bismuth_int *n, double *a, const bismuth_int *lda,
              bismuth_int *ipiv, double *work, const bismuth_int *lwork, bismuth_int *info);
void dsytrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const double *a,
              const bismuth_int *lda, const bismuth_int *ipiv, double *b, const bismuth_int *ldb, bismuth_int *info);
void dsysv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, double *a, const bismuth_int *lda,
             bismuth_int *ipiv, double *b, const bismuth_int *ldb, double *work, const bismuth_int *lwork, bismuth_int *info);
void chetrf_(const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda,
              bismuth_int *ipiv, void *work, const bismuth_int *lwork, bismuth_int *info);
void chetrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const void *a,
              const bismuth_int *lda, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void chesv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, void *a, const bismuth_int *lda,
             bismuth_int *ipiv, void *b, const bismuth_int *ldb, void *work, const bismuth_int *lwork, bismuth_int *info);
void zhetrf_(const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda,
              bismuth_int *ipiv, void *work, const bismuth_int *lwork, bismuth_int *info);
void zhetrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const void *a,
              const bismuth_int *lda, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void zhesv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, void *a, const bismuth_int *lda,
             bismuth_int *ipiv, void *b, const bismuth_int *ldb, void *work, const bismuth_int *lwork, bismuth_int *info);
#endif

#ifndef _LAPACKE_H_
bismuth_int LAPACKE_ssytrf(int layout, char uplo, bismuth_int n,
                            float *a, bismuth_int lda, bismuth_int *ipiv);
bismuth_int LAPACKE_ssytrf_work(int layout, char uplo, bismuth_int n,
                                 float *a, bismuth_int lda, bismuth_int *ipiv, float *work, bismuth_int lwork);
bismuth_int LAPACKE_ssytrs(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            const float *a, bismuth_int lda, const bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_ssytrs_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 const float *a, bismuth_int lda, const bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_ssysv(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            float *a, bismuth_int lda, bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_ssysv_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 float *a, bismuth_int lda, bismuth_int *ipiv, float *b, bismuth_int ldb, float *work, bismuth_int lwork);
bismuth_int LAPACKE_dsytrf(int layout, char uplo, bismuth_int n,
                            double *a, bismuth_int lda, bismuth_int *ipiv);
bismuth_int LAPACKE_dsytrf_work(int layout, char uplo, bismuth_int n,
                                 double *a, bismuth_int lda, bismuth_int *ipiv, double *work, bismuth_int lwork);
bismuth_int LAPACKE_dsytrs(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            const double *a, bismuth_int lda, const bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dsytrs_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 const double *a, bismuth_int lda, const bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dsysv(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            double *a, bismuth_int lda, bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dsysv_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 double *a, bismuth_int lda, bismuth_int *ipiv, double *b, bismuth_int ldb, double *work, bismuth_int lwork);
bismuth_int LAPACKE_chetrf(int layout, char uplo, bismuth_int n,
                            void *a, bismuth_int lda, bismuth_int *ipiv);
bismuth_int LAPACKE_chetrf_work(int layout, char uplo, bismuth_int n,
                                 void *a, bismuth_int lda, bismuth_int *ipiv, void *work, bismuth_int lwork);
bismuth_int LAPACKE_chetrs(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            const void *a, bismuth_int lda, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_chetrs_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 const void *a, bismuth_int lda, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_chesv(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            void *a, bismuth_int lda, bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_chesv_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 void *a, bismuth_int lda, bismuth_int *ipiv, void *b, bismuth_int ldb, void *work, bismuth_int lwork);
bismuth_int LAPACKE_zhetrf(int layout, char uplo, bismuth_int n,
                            void *a, bismuth_int lda, bismuth_int *ipiv);
bismuth_int LAPACKE_zhetrf_work(int layout, char uplo, bismuth_int n,
                                 void *a, bismuth_int lda, bismuth_int *ipiv, void *work, bismuth_int lwork);
bismuth_int LAPACKE_zhetrs(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            const void *a, bismuth_int lda, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zhetrs_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 const void *a, bismuth_int lda, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zhesv(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                            void *a, bismuth_int lda, bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zhesv_work(int layout, char uplo, bismuth_int n, bismuth_int nrhs,
                                 void *a, bismuth_int lda, bismuth_int *ipiv, void *b, bismuth_int ldb, void *work, bismuth_int lwork);
#endif

#ifdef __cplusplus
}
#endif
#endif
