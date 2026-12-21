#ifndef BISMUTH_ROTATION_H
#define BISMUTH_ROTATION_H
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif
#ifndef CBLAS_H
void cblas_srot(bismuth_int n, float *x, bismuth_int ix, float *y, bismuth_int iy, float c, float s);
void cblas_drot(bismuth_int n, double *x, bismuth_int ix, double *y, bismuth_int iy, double c, double s);
void cblas_csrot(bismuth_int n, void *x, bismuth_int ix, void *y, bismuth_int iy, float c, float s);
void cblas_zdrot(bismuth_int n, void *x, bismuth_int ix, void *y, bismuth_int iy, double c, double s);
void cblas_srotm(bismuth_int n, float *x, bismuth_int ix, float *y, bismuth_int iy, const float *p);
void cblas_drotm(bismuth_int n, double *x, bismuth_int ix, double *y, bismuth_int iy, const double *p);
void cblas_srotg(float *a, float *b, float *c, float *s);
void cblas_drotg(double *a, double *b, double *c, double *s);
void cblas_crotg(void *a, void *b, float *c, void *s);
void cblas_zrotg(void *a, void *b, double *c, void *s);
void cblas_srotmg(float *d1, float *d2, float *x, float y, float *p);
void cblas_drotmg(double *d1, double *d2, double *x, double y, double *p);
#endif
void srot_(const bismuth_int *n, float *x, const bismuth_int *ix, float *y, const bismuth_int *iy, const float *c, const float *s);
void drot_(const bismuth_int *n, double *x, const bismuth_int *ix, double *y, const bismuth_int *iy, const double *c, const double *s);
void csrot_(const bismuth_int *n, void *x, const bismuth_int *ix, void *y, const bismuth_int *iy, const float *c, const float *s);
void zdrot_(const bismuth_int *n, void *x, const bismuth_int *ix, void *y, const bismuth_int *iy, const double *c, const double *s);
void srotm_(const bismuth_int *n, float *x, const bismuth_int *ix, float *y, const bismuth_int *iy, const float *p);
void drotm_(const bismuth_int *n, double *x, const bismuth_int *ix, double *y, const bismuth_int *iy, const double *p);
void srotg_(float *a, float *b, float *c, float *s);
void drotg_(double *a, double *b, double *c, double *s);
void crotg_(void *a, const void *b, float *c, void *s);
void zrotg_(void *a, const void *b, double *c, void *s);
void srotmg_(float *d1, float *d2, float *x, const float *y, float *p);
void drotmg_(double *d1, double *d2, double *x, const double *y, double *p);
#ifdef __cplusplus
}
#endif
#endif
