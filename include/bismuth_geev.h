#ifndef BISMUTH_GEEV_H
#define BISMUTH_GEEV_H
#include "bismuth_int.h"
#include "bismuth_lapacke.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LAPACK_H
#define BISMUTH_REAL_GEEV(P, T) \
    void P##geev_(const char *jobvl, const char *jobvr, const bismuth_int *n, T *a, const bismuth_int *lda, \
                  T *wr, T *wi, T *vl, const bismuth_int *ldvl, T *vr, const bismuth_int *ldvr, \
                  T *work, const bismuth_int *lwork, bismuth_int *info);
BISMUTH_REAL_GEEV(s, float)
BISMUTH_REAL_GEEV(d, double)
#undef BISMUTH_REAL_GEEV
#define BISMUTH_GEEV(P, T) \
    void P##geev_(const char *jobvl, const char *jobvr, const bismuth_int *n, void *a, const bismuth_int *lda, \
                  void *w, void *vl, const bismuth_int *ldvl, void *vr, const bismuth_int *ldvr, \
                  void *work, const bismuth_int *lwork, T *rwork, bismuth_int *info);

BISMUTH_GEEV(c, float)
BISMUTH_GEEV(z, double)

#undef BISMUTH_GEEV
#endif

#ifndef _LAPACKE_H_
#define BISMUTH_REAL_GEEV_C(P, T) \
    bismuth_int LAPACKE_##P##geev(int layout, char jobvl, char jobvr, bismuth_int n, T *a, bismuth_int lda, \
        T *wr, T *wi, T *vl, bismuth_int ldvl, T *vr, bismuth_int ldvr); \
    bismuth_int LAPACKE_##P##geev_work(int layout, char jobvl, char jobvr, bismuth_int n, T *a, bismuth_int lda, \
        T *wr, T *wi, T *vl, bismuth_int ldvl, T *vr, bismuth_int ldvr, T *work, bismuth_int lwork);
#define BISMUTH_COMPLEX_GEEV_C(P, T, R) \
    bismuth_int LAPACKE_##P##geev(int layout, char jobvl, char jobvr, bismuth_int n, T *a, bismuth_int lda, \
        T *w, T *vl, bismuth_int ldvl, T *vr, bismuth_int ldvr); \
    bismuth_int LAPACKE_##P##geev_work(int layout, char jobvl, char jobvr, bismuth_int n, T *a, bismuth_int lda, \
        T *w, T *vl, bismuth_int ldvl, T *vr, bismuth_int ldvr, T *work, bismuth_int lwork, R *rwork);
BISMUTH_REAL_GEEV_C(s, float)
BISMUTH_REAL_GEEV_C(d, double)
BISMUTH_COMPLEX_GEEV_C(c, lapack_complex_float, float)
BISMUTH_COMPLEX_GEEV_C(z, lapack_complex_double, double)
#undef BISMUTH_REAL_GEEV_C
#undef BISMUTH_COMPLEX_GEEV_C
#endif

#ifdef __cplusplus
}
#endif

#endif
