#ifndef BISMUTH_EIGEN_H
#define BISMUTH_EIGEN_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
void ssyev_(const char *jobz, const char *uplo, const bismuth_int *n, float *a, const bismuth_int *lda,
            float *w, float *work, const bismuth_int *lwork, bismuth_int *info);
void dsyev_(const char *jobz, const char *uplo, const bismuth_int *n, double *a, const bismuth_int *lda,
            double *w, double *work, const bismuth_int *lwork, bismuth_int *info);
void cheev_(const char *jobz, const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda,
            float *w, void *work, const bismuth_int *lwork, float *rwork, bismuth_int *info);
void zheev_(const char *jobz, const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda,
            double *w, void *work, const bismuth_int *lwork, double *rwork, bismuth_int *info);
#endif

#ifndef _LAPACKE_H_
bismuth_int LAPACKE_ssyev(int layout, char jobz, char uplo, bismuth_int n, float *a, bismuth_int lda, float *w);
bismuth_int LAPACKE_dsyev(int layout, char jobz, char uplo, bismuth_int n, double *a, bismuth_int lda, double *w);
bismuth_int LAPACKE_cheev(int layout, char jobz, char uplo, bismuth_int n, void *a, bismuth_int lda, float *w);
bismuth_int LAPACKE_zheev(int layout, char jobz, char uplo, bismuth_int n, void *a, bismuth_int lda, double *w);
bismuth_int LAPACKE_ssyev_work(int layout, char jobz, char uplo, bismuth_int n, float *a, bismuth_int lda,
                              float *w, float *work, bismuth_int lwork);
bismuth_int LAPACKE_dsyev_work(int layout, char jobz, char uplo, bismuth_int n, double *a, bismuth_int lda,
                              double *w, double *work, bismuth_int lwork);
bismuth_int LAPACKE_cheev_work(int layout, char jobz, char uplo, bismuth_int n, void *a, bismuth_int lda,
                              float *w, void *work, bismuth_int lwork, float *rwork);
bismuth_int LAPACKE_zheev_work(int layout, char jobz, char uplo, bismuth_int n, void *a, bismuth_int lda,
                              double *w, void *work, bismuth_int lwork, double *rwork);
#endif

#ifdef __cplusplus
}
#endif
#endif
