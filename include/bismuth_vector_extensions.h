#ifndef BISMUTH_VECTOR_EXTENSIONS_H
#define BISMUTH_VECTOR_EXTENSIONS_H
#include "bismuth_int.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#ifndef CBLAS_H
float cblas_ssum(bismuth_int n, const float *x, bismuth_int inc);
float cblas_samin(bismuth_int n, const float *x, bismuth_int inc);
float cblas_samax(bismuth_int n, const float *x, bismuth_int inc);
size_t cblas_isamin(bismuth_int n, const float *x, bismuth_int inc);
size_t cblas_ismin(bismuth_int n, const float *x, bismuth_int inc);
size_t cblas_ismax(bismuth_int n, const float *x, bismuth_int inc);
void cblas_saxpby(bismuth_int n, float alpha, const float *x, bismuth_int ix, float beta, float *y, bismuth_int iy);
double cblas_dsum(bismuth_int n, const double *x, bismuth_int inc);
double cblas_damin(bismuth_int n, const double *x, bismuth_int inc);
double cblas_damax(bismuth_int n, const double *x, bismuth_int inc);
size_t cblas_idamin(bismuth_int n, const double *x, bismuth_int inc);
size_t cblas_idmin(bismuth_int n, const double *x, bismuth_int inc);
size_t cblas_idmax(bismuth_int n, const double *x, bismuth_int inc);
void cblas_daxpby(bismuth_int n, double alpha, const double *x, bismuth_int ix, double beta, double *y, bismuth_int iy);
float cblas_scsum(bismuth_int n, const void *x, bismuth_int inc);
float cblas_scamin(bismuth_int n, const void *x, bismuth_int inc);
float cblas_scamax(bismuth_int n, const void *x, bismuth_int inc);
size_t cblas_icamin(bismuth_int n, const void *x, bismuth_int inc);
size_t cblas_icmin(bismuth_int n, const void *x, bismuth_int inc);
size_t cblas_icmax(bismuth_int n, const void *x, bismuth_int inc);
void cblas_caxpby(bismuth_int n, const void *alpha, const void *x, bismuth_int ix, const void *beta, void *y, bismuth_int iy);
void cblas_caxpyc(bismuth_int n, const void *alpha, const void *x, bismuth_int ix, void *y, bismuth_int iy);
double cblas_dzsum(bismuth_int n, const void *x, bismuth_int inc);
double cblas_dzamin(bismuth_int n, const void *x, bismuth_int inc);
double cblas_dzamax(bismuth_int n, const void *x, bismuth_int inc);
size_t cblas_izamin(bismuth_int n, const void *x, bismuth_int inc);
size_t cblas_izmin(bismuth_int n, const void *x, bismuth_int inc);
size_t cblas_izmax(bismuth_int n, const void *x, bismuth_int inc);
void cblas_zaxpby(bismuth_int n, const void *alpha, const void *x, bismuth_int ix, const void *beta, void *y, bismuth_int iy);
void cblas_zaxpyc(bismuth_int n, const void *alpha, const void *x, bismuth_int ix, void *y, bismuth_int iy);
#endif
float ssum_(const bismuth_int *n, const float *x, const bismuth_int *inc);
float samin_(const bismuth_int *n, const float *x, const bismuth_int *inc);
float samax_(const bismuth_int *n, const float *x, const bismuth_int *inc);
bismuth_int isamin_(const bismuth_int *n, const float *x, const bismuth_int *inc);
bismuth_int ismin_(const bismuth_int *n, const float *x, const bismuth_int *inc);
bismuth_int ismax_(const bismuth_int *n, const float *x, const bismuth_int *inc);
void saxpby_(const bismuth_int *n, const float *alpha, const float *x, const bismuth_int *ix, const float *beta, float *y, const bismuth_int *iy);
double dsum_(const bismuth_int *n, const double *x, const bismuth_int *inc);
double damin_(const bismuth_int *n, const double *x, const bismuth_int *inc);
double damax_(const bismuth_int *n, const double *x, const bismuth_int *inc);
bismuth_int idamin_(const bismuth_int *n, const double *x, const bismuth_int *inc);
bismuth_int idmin_(const bismuth_int *n, const double *x, const bismuth_int *inc);
bismuth_int idmax_(const bismuth_int *n, const double *x, const bismuth_int *inc);
void daxpby_(const bismuth_int *n, const double *alpha, const double *x, const bismuth_int *ix, const double *beta, double *y, const bismuth_int *iy);
float scsum_(const bismuth_int *n, const void *x, const bismuth_int *inc);
float scamin_(const bismuth_int *n, const void *x, const bismuth_int *inc);
float scamax_(const bismuth_int *n, const void *x, const bismuth_int *inc);
bismuth_int icamin_(const bismuth_int *n, const void *x, const bismuth_int *inc);
void caxpby_(const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *ix, const void *beta, void *y, const bismuth_int *iy);
void caxpyc_(const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *ix, void *y, const bismuth_int *iy);
double dzsum_(const bismuth_int *n, const void *x, const bismuth_int *inc);
double dzamin_(const bismuth_int *n, const void *x, const bismuth_int *inc);
double dzamax_(const bismuth_int *n, const void *x, const bismuth_int *inc);
bismuth_int izamin_(const bismuth_int *n, const void *x, const bismuth_int *inc);
void zaxpby_(const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *ix, const void *beta, void *y, const bismuth_int *iy);
void zaxpyc_(const bismuth_int *n, const void *alpha, const void *x, const bismuth_int *ix, void *y, const bismuth_int *iy);
#ifdef __cplusplus
}
#endif
#endif
