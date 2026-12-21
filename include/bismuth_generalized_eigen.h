#ifndef BISMUTH_GENERALIZED_EIGEN_H
#define BISMUTH_GENERALIZED_EIGEN_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
void ssygv_(const bismuth_int *itype, const char *jobz, const char *uplo, const bismuth_int *n,
            float *a, const bismuth_int *lda, float *b, const bismuth_int *ldb, float *w,
            float *work, const bismuth_int *lwork, bismuth_int *info);
void dsygv_(const bismuth_int *itype, const char *jobz, const char *uplo, const bismuth_int *n,
            double *a, const bismuth_int *lda, double *b, const bismuth_int *ldb, double *w,
            double *work, const bismuth_int *lwork, bismuth_int *info);
void chegv_(const bismuth_int *itype, const char *jobz, const char *uplo, const bismuth_int *n,
            void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb, float *w,
            void *work, const bismuth_int *lwork, float *rwork, bismuth_int *info);
void zhegv_(const bismuth_int *itype, const char *jobz, const char *uplo, const bismuth_int *n,
            void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb, double *w,
            void *work, const bismuth_int *lwork, double *rwork, bismuth_int *info);
#endif

#ifndef _LAPACKE_H_
bismuth_int LAPACKE_ssygv(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                          float *a, bismuth_int lda, float *b, bismuth_int ldb, float *w);
bismuth_int LAPACKE_ssygv_work(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                               float *a, bismuth_int lda, float *b, bismuth_int ldb, float *w, float *work, bismuth_int lwork);
bismuth_int LAPACKE_dsygv(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                          double *a, bismuth_int lda, double *b, bismuth_int ldb, double *w);
bismuth_int LAPACKE_dsygv_work(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                               double *a, bismuth_int lda, double *b, bismuth_int ldb, double *w, double *work, bismuth_int lwork);
bismuth_int LAPACKE_chegv(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                          void *a, bismuth_int lda, void *b, bismuth_int ldb, float *w);
bismuth_int LAPACKE_chegv_work(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                               void *a, bismuth_int lda, void *b, bismuth_int ldb, float *w, void *work, bismuth_int lwork, float *rwork);
bismuth_int LAPACKE_zhegv(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                          void *a, bismuth_int lda, void *b, bismuth_int ldb, double *w);
bismuth_int LAPACKE_zhegv_work(int layout, bismuth_int itype, char jobz, char uplo, bismuth_int n,
                               void *a, bismuth_int lda, void *b, bismuth_int ldb, double *w, void *work, bismuth_int lwork, double *rwork);
#endif

#ifdef __cplusplus
}
#endif
#endif
