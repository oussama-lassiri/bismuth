#ifndef BISMUTH_LEVEL1_H
#define BISMUTH_LEVEL1_H
#include <stddef.h>
#include "bismuth_int.h"
#if defined(__cplusplus) || defined(__STDC_NO_COMPLEX__)
typedef struct { float re, im; } bismuth_complex_float;
typedef struct { double re, im; } bismuth_complex_double;
#else
typedef float _Complex bismuth_complex_float;
typedef double _Complex bismuth_complex_double;
#endif
#ifdef __cplusplus
extern "C" {
#endif

#ifndef CBLAS_H
float cblas_sdot(bismuth_int n, const float *x, bismuth_int incx, const float *y, bismuth_int incy);
void cblas_saxpy(bismuth_int n, float alpha, const float *x, bismuth_int incx, float *y, bismuth_int incy);
void cblas_scopy(bismuth_int n, const float *x, bismuth_int incx, float *y, bismuth_int incy);
void cblas_sswap(bismuth_int n, float *x, bismuth_int incx, float *y, bismuth_int incy);
void cblas_sscal(bismuth_int n, float alpha, float *x, bismuth_int incx);
float cblas_sasum(bismuth_int n, const float *x, bismuth_int incx);
float cblas_snrm2(bismuth_int n, const float *x, bismuth_int incx);
size_t cblas_isamax(bismuth_int n, const float *x, bismuth_int incx);
double cblas_ddot(bismuth_int n, const double *x, bismuth_int incx, const double *y, bismuth_int incy);
void cblas_daxpy(bismuth_int n, double alpha, const double *x, bismuth_int incx, double *y, bismuth_int incy);
void cblas_dcopy(bismuth_int n, const double *x, bismuth_int incx, double *y, bismuth_int incy);
void cblas_dswap(bismuth_int n, double *x, bismuth_int incx, double *y, bismuth_int incy);
void cblas_dscal(bismuth_int n, double alpha, double *x, bismuth_int incx);
double cblas_dasum(bismuth_int n, const double *x, bismuth_int incx);
double cblas_dnrm2(bismuth_int n, const double *x, bismuth_int incx);
size_t cblas_idamax(bismuth_int n, const double *x, bismuth_int incx);
bismuth_complex_float cblas_cdotu(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy);
void cblas_cdotu_sub(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *result);
bismuth_complex_float cblas_cdotc(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy);
void cblas_cdotc_sub(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *result);
void cblas_caxpy(bismuth_int n, const void *alpha, const void *x, bismuth_int incx, void *y, bismuth_int incy);
void cblas_ccopy(bismuth_int n, const void *x, bismuth_int incx, void *y, bismuth_int incy);
void cblas_cswap(bismuth_int n, void *x, bismuth_int incx, void *y, bismuth_int incy);
void cblas_cscal(bismuth_int n, const void *alpha, void *x, bismuth_int incx);
void cblas_csscal(bismuth_int n, float alpha, void *x, bismuth_int incx);
float cblas_scasum(bismuth_int n, const void *x, bismuth_int incx);
float cblas_scnrm2(bismuth_int n, const void *x, bismuth_int incx);
size_t cblas_icamax(bismuth_int n, const void *x, bismuth_int incx);
bismuth_complex_double cblas_zdotu(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy);
void cblas_zdotu_sub(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *result);
bismuth_complex_double cblas_zdotc(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy);
void cblas_zdotc_sub(bismuth_int n, const void *x, bismuth_int incx, const void *y, bismuth_int incy, void *result);
void cblas_zaxpy(bismuth_int n, const void *alpha, const void *x, bismuth_int incx, void *y, bismuth_int incy);
void cblas_zcopy(bismuth_int n, const void *x, bismuth_int incx, void *y, bismuth_int incy);
void cblas_zswap(bismuth_int n, void *x, bismuth_int incx, void *y, bismuth_int incy);
void cblas_zscal(bismuth_int n, const void *alpha, void *x, bismuth_int incx);
void cblas_zdscal(bismuth_int n, double alpha, void *x, bismuth_int incx);
double cblas_dzasum(bismuth_int n, const void *x, bismuth_int incx);
double cblas_dznrm2(bismuth_int n, const void *x, bismuth_int incx);
size_t cblas_izamax(bismuth_int n, const void *x, bismuth_int incx);
double cblas_dsdot(bismuth_int n, const float *x, bismuth_int incx, const float *y, bismuth_int incy);
float cblas_sdsdot(bismuth_int n, float bias, const float *x, bismuth_int incx, const float *y, bismuth_int incy);
#endif

float sdot_(const bismuth_int *n, const float *x, const bismuth_int *incx, const float *y, const bismuth_int *incy);
void saxpy_(const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *incx, float *y, const bismuth_int *incy);
void scopy_(const bismuth_int *n, const float *x, const bismuth_int *incx, float *y, const bismuth_int *incy);
void sswap_(const bismuth_int *n, float *x, const bismuth_int *incx, float *y, const bismuth_int *incy);
void sscal_(const bismuth_int *n, const float *alpha, float *x, const bismuth_int *incx);
float sasum_(const bismuth_int *n, const float *x, const bismuth_int *incx);
float snrm2_(const bismuth_int *n, const float *x, const bismuth_int *incx);
bismuth_int isamax_(const bismuth_int *n, const float *x, const bismuth_int *incx);
double ddot_(const bismuth_int *n, const double *x, const bismuth_int *incx, const double *y, const bismuth_int *incy);
void daxpy_(const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *incx, double *y, const bismuth_int *incy);
void dcopy_(const bismuth_int *n, const double *x, const bismuth_int *incx, double *y, const bismuth_int *incy);
void dswap_(const bismuth_int *n, double *x, const bismuth_int *incx, double *y, const bismuth_int *incy);
void dscal_(const bismuth_int *n, const double *alpha, double *x, const bismuth_int *incx);
double dasum_(const bismuth_int *n, const double *x, const bismuth_int *incx);
double dnrm2_(const bismuth_int *n, const double *x, const bismuth_int *incx);
bismuth_int idamax_(const bismuth_int *n, const double *x, const bismuth_int *incx);
bismuth_complex_float cdotu_(const bismuth_int *n, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy);
bismuth_complex_float cdotc_(const bismuth_int *n, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy);
void caxpy_(const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, void *y, const bismuth_int *incy);
void ccopy_(const bismuth_int *n, const void *x, const bismuth_int *incx, void *y, const bismuth_int *incy);
void cswap_(const bismuth_int *n, void *x, const bismuth_int *incx, void *y, const bismuth_int *incy);
void cscal_(const bismuth_int *n, const void *alpha, void *x, const bismuth_int *incx);
void csscal_(const bismuth_int *n, const float *alpha, void *x, const bismuth_int *incx);
float scasum_(const bismuth_int *n, const void *x, const bismuth_int *incx);
float scnrm2_(const bismuth_int *n, const void *x, const bismuth_int *incx);
bismuth_int icamax_(const bismuth_int *n, const void *x, const bismuth_int *incx);
bismuth_complex_double zdotu_(const bismuth_int *n, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy);
bismuth_complex_double zdotc_(const bismuth_int *n, const void *x, const bismuth_int *incx, const void *y, const bismuth_int *incy);
void zaxpy_(const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *incx, void *y, const bismuth_int *incy);
void zcopy_(const bismuth_int *n, const void *x, const bismuth_int *incx, void *y, const bismuth_int *incy);
void zswap_(const bismuth_int *n, void *x, const bismuth_int *incx, void *y, const bismuth_int *incy);
void zscal_(const bismuth_int *n, const void *alpha, void *x, const bismuth_int *incx);
void zdscal_(const bismuth_int *n, const double *alpha, void *x, const bismuth_int *incx);
double dzasum_(const bismuth_int *n, const void *x, const bismuth_int *incx);
double dznrm2_(const bismuth_int *n, const void *x, const bismuth_int *incx);
bismuth_int izamax_(const bismuth_int *n, const void *x, const bismuth_int *incx);
double dsdot_(const bismuth_int *n, const float *x, const bismuth_int *incx, const float *y, const bismuth_int *incy);
float sdsdot_(const bismuth_int *n, const float *bias, const float *x, const bismuth_int *incx, const float *y, const bismuth_int *incy);

#ifdef __cplusplus
}
#endif
#endif
