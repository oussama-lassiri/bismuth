#ifndef BISMUTH_EXTENSIONS_H
#define BISMUTH_EXTENSIONS_H

#include "bismuth_int.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CBLAS_H
#define BISMUTH_MATRIX_CBLAS(P, T, SCALAR) \
    void cblas_##P##omatcopy(int order, int trans, bismuth_int m, bismuth_int n, SCALAR alpha, \
                             const T *a, bismuth_int lda, T *b, bismuth_int ldb); \
    void cblas_##P##imatcopy(int order, int trans, bismuth_int m, bismuth_int n, SCALAR alpha, \
                             T *a, bismuth_int lda, bismuth_int ldb); \
    void cblas_##P##geadd(int order, int ta, int tc, bismuth_int m, bismuth_int n, SCALAR alpha, \
                          const T *a, bismuth_int lda, SCALAR beta, T *c, bismuth_int ldc);

BISMUTH_MATRIX_CBLAS(s, float, float)
BISMUTH_MATRIX_CBLAS(d, double, double)
BISMUTH_MATRIX_CBLAS(c, float, const float *)
BISMUTH_MATRIX_CBLAS(z, double, const double *)

#define BISMUTH_GEMMT_CBLAS(P, NAME, T, SCALAR) \
    void cblas_##P##NAME(int order, int uplo, int ta, int tb, bismuth_int n, bismuth_int k, \
                         SCALAR alpha, const T *a, bismuth_int lda, const T *b, bismuth_int ldb, \
                         SCALAR beta, T *c, bismuth_int ldc);

BISMUTH_GEMMT_CBLAS(s, gemmt, float, float)
BISMUTH_GEMMT_CBLAS(d, gemmt, double, double)
BISMUTH_GEMMT_CBLAS(c, gemmt, void, const void *)
BISMUTH_GEMMT_CBLAS(z, gemmt, void, const void *)
BISMUTH_GEMMT_CBLAS(s, gemmtr, float, float)
BISMUTH_GEMMT_CBLAS(d, gemmtr, double, double)
BISMUTH_GEMMT_CBLAS(c, gemmtr, void, const void *)
BISMUTH_GEMMT_CBLAS(z, gemmtr, void, const void *)

#undef BISMUTH_GEMMT_CBLAS
#undef BISMUTH_MATRIX_CBLAS
#endif

#define BISMUTH_MATRIX_FORTRAN(P, T) \
    void P##omatcopy_(const char *order, const char *trans, const bismuth_int *m, const bismuth_int *n, \
                      const T *alpha, const T *a, const bismuth_int *lda, T *b, const bismuth_int *ldb); \
    void P##imatcopy_(const char *order, const char *trans, const bismuth_int *m, const bismuth_int *n, \
                      const T *alpha, T *a, const bismuth_int *lda, const bismuth_int *ldb); \
    void P##geadd_(const bismuth_int *m, const bismuth_int *n, const T *alpha, const T *a, \
                   const bismuth_int *lda, const T *beta, T *c, const bismuth_int *ldc, const char *ta, const char *tc);

BISMUTH_MATRIX_FORTRAN(s, float)
BISMUTH_MATRIX_FORTRAN(d, double)
BISMUTH_MATRIX_FORTRAN(c, float)
BISMUTH_MATRIX_FORTRAN(z, double)

#define BISMUTH_GEMMT_FORTRAN(P, NAME, T) \
    void P##NAME##_(const char *uplo, const char *ta, const char *tb, const bismuth_int *n, const bismuth_int *k, \
                    const T *alpha, const T *a, const bismuth_int *lda, const T *b, const bismuth_int *ldb, \
                    const T *beta, T *c, const bismuth_int *ldc);

BISMUTH_GEMMT_FORTRAN(s, gemmt, float)
BISMUTH_GEMMT_FORTRAN(d, gemmt, double)
BISMUTH_GEMMT_FORTRAN(c, gemmt, void)
BISMUTH_GEMMT_FORTRAN(z, gemmt, void)
BISMUTH_GEMMT_FORTRAN(s, gemmtr, float)
BISMUTH_GEMMT_FORTRAN(d, gemmtr, double)
BISMUTH_GEMMT_FORTRAN(c, gemmtr, void)
BISMUTH_GEMMT_FORTRAN(z, gemmtr, void)

#undef BISMUTH_MATRIX_FORTRAN
#undef BISMUTH_GEMMT_FORTRAN

#ifdef __cplusplus
}
#endif

#endif
