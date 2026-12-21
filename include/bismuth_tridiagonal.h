#ifndef BISMUTH_TRIDIAGONAL_H
#define BISMUTH_TRIDIAGONAL_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
void sgttrf_(const bismuth_int *n, float *dl, float *d, float *du, float *du2, bismuth_int *ipiv, bismuth_int *info);
void sgttrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const float *dl, const float *d, const float *du, const float *du2, const bismuth_int *ipiv, float *b, const bismuth_int *ldb, bismuth_int *info);
void sgtsv_(const bismuth_int *n, const bismuth_int *nrhs, float *dl, float *d, float *du, float *b, const bismuth_int *ldb, bismuth_int *info);
void dgttrf_(const bismuth_int *n, double *dl, double *d, double *du, double *du2, bismuth_int *ipiv, bismuth_int *info);
void dgttrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const double *dl, const double *d, const double *du, const double *du2, const bismuth_int *ipiv, double *b, const bismuth_int *ldb, bismuth_int *info);
void dgtsv_(const bismuth_int *n, const bismuth_int *nrhs, double *dl, double *d, double *du, double *b, const bismuth_int *ldb, bismuth_int *info);
void cgttrf_(const bismuth_int *n, void *dl, void *d, void *du, void *du2, bismuth_int *ipiv, bismuth_int *info);
void cgttrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const void *dl, const void *d, const void *du, const void *du2, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void cgtsv_(const bismuth_int *n, const bismuth_int *nrhs, void *dl, void *d, void *du, void *b, const bismuth_int *ldb, bismuth_int *info);
void zgttrf_(const bismuth_int *n, void *dl, void *d, void *du, void *du2, bismuth_int *ipiv, bismuth_int *info);
void zgttrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const void *dl, const void *d, const void *du, const void *du2, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void zgtsv_(const bismuth_int *n, const bismuth_int *nrhs, void *dl, void *d, void *du, void *b, const bismuth_int *ldb, bismuth_int *info);
#endif

#ifndef _LAPACKE_H_
bismuth_int LAPACKE_sgttrf(bismuth_int n, float *dl, float *d, float *du, float *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_sgttrs(int layout, char trans, bismuth_int n, bismuth_int nrhs, const float *dl, const float *d, const float *du, const float *du2, const bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_sgtsv(int layout, bismuth_int n, bismuth_int nrhs, float *dl, float *d, float *du, float *b, bismuth_int ldb);
bismuth_int LAPACKE_sgttrf_work(bismuth_int n, float *dl, float *d, float *du, float *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_sgttrs_work(int layout, char trans, bismuth_int n, bismuth_int nrhs, const float *dl, const float *d, const float *du, const float *du2, const bismuth_int *ipiv, float *b, bismuth_int ldb);
bismuth_int LAPACKE_sgtsv_work(int layout, bismuth_int n, bismuth_int nrhs, float *dl, float *d, float *du, float *b, bismuth_int ldb);
bismuth_int LAPACKE_dgttrf(bismuth_int n, double *dl, double *d, double *du, double *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_dgttrs(int layout, char trans, bismuth_int n, bismuth_int nrhs, const double *dl, const double *d, const double *du, const double *du2, const bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dgtsv(int layout, bismuth_int n, bismuth_int nrhs, double *dl, double *d, double *du, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dgttrf_work(bismuth_int n, double *dl, double *d, double *du, double *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_dgttrs_work(int layout, char trans, bismuth_int n, bismuth_int nrhs, const double *dl, const double *d, const double *du, const double *du2, const bismuth_int *ipiv, double *b, bismuth_int ldb);
bismuth_int LAPACKE_dgtsv_work(int layout, bismuth_int n, bismuth_int nrhs, double *dl, double *d, double *du, double *b, bismuth_int ldb);
bismuth_int LAPACKE_cgttrf(bismuth_int n, void *dl, void *d, void *du, void *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_cgttrs(int layout, char trans, bismuth_int n, bismuth_int nrhs, const void *dl, const void *d, const void *du, const void *du2, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_cgtsv(int layout, bismuth_int n, bismuth_int nrhs, void *dl, void *d, void *du, void *b, bismuth_int ldb);
bismuth_int LAPACKE_cgttrf_work(bismuth_int n, void *dl, void *d, void *du, void *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_cgttrs_work(int layout, char trans, bismuth_int n, bismuth_int nrhs, const void *dl, const void *d, const void *du, const void *du2, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_cgtsv_work(int layout, bismuth_int n, bismuth_int nrhs, void *dl, void *d, void *du, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgttrf(bismuth_int n, void *dl, void *d, void *du, void *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_zgttrs(int layout, char trans, bismuth_int n, bismuth_int nrhs, const void *dl, const void *d, const void *du, const void *du2, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgtsv(int layout, bismuth_int n, bismuth_int nrhs, void *dl, void *d, void *du, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgttrf_work(bismuth_int n, void *dl, void *d, void *du, void *du2, bismuth_int *ipiv);
bismuth_int LAPACKE_zgttrs_work(int layout, char trans, bismuth_int n, bismuth_int nrhs, const void *dl, const void *d, const void *du, const void *du2, const bismuth_int *ipiv, void *b, bismuth_int ldb);
bismuth_int LAPACKE_zgtsv_work(int layout, bismuth_int n, bismuth_int nrhs, void *dl, void *d, void *du, void *b, bismuth_int ldb);
#endif

#ifdef __cplusplus
}
#endif
#endif
