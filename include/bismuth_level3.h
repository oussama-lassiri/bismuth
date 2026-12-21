#ifndef BISMUTH_LEVEL3_H
#define BISMUTH_LEVEL3_H
#include "bismuth_int.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CBLAS_H
#define BISMUTH_C_TRMM(p,T,S) \
void cblas_##p##trmm(int order, int side, int uplo, int trans, int diag, bismuth_int m, bismuth_int n, \
                     S alpha, const T *a, bismuth_int lda, T *b, bismuth_int ldb);
#define BISMUTH_C_SYMM(fn,T,S) \
void cblas_##fn(int order, int side, int uplo, bismuth_int m, bismuth_int n, S alpha, const T *a, bismuth_int lda, \
                const T *b, bismuth_int ldb, S beta, T *c, bismuth_int ldc);
#define BISMUTH_C_R2K(fn,T,S,B) \
void cblas_##fn(int order, int uplo, int trans, bismuth_int n, bismuth_int k, S alpha, const T *a, bismuth_int lda, \
                const T *b, bismuth_int ldb, B beta, T *c, bismuth_int ldc);
BISMUTH_C_TRMM(s,float,float)
BISMUTH_C_TRMM(d,double,double)
BISMUTH_C_TRMM(c,void,const void *)
BISMUTH_C_TRMM(z,void,const void *)
BISMUTH_C_SYMM(ssymm,float,float)
BISMUTH_C_SYMM(dsymm,double,double)
BISMUTH_C_SYMM(csymm,void,const void *)
BISMUTH_C_SYMM(zsymm,void,const void *)
BISMUTH_C_SYMM(chemm,void,const void *)
BISMUTH_C_SYMM(zhemm,void,const void *)
BISMUTH_C_R2K(ssyr2k,float,float,float)
BISMUTH_C_R2K(dsyr2k,double,double,double)
BISMUTH_C_R2K(csyr2k,void,const void *,const void *)
BISMUTH_C_R2K(zsyr2k,void,const void *,const void *)
BISMUTH_C_R2K(cher2k,void,const void *,float)
BISMUTH_C_R2K(zher2k,void,const void *,double)
void cblas_csyrk(int order, int uplo, int trans, bismuth_int n, bismuth_int k, const void *alpha,
                const void *a, bismuth_int lda, const void *beta, void *c, bismuth_int ldc);
void cblas_zsyrk(int order, int uplo, int trans, bismuth_int n, bismuth_int k, const void *alpha,
                const void *a, bismuth_int lda, const void *beta, void *c, bismuth_int ldc);
#undef BISMUTH_C_TRMM
#undef BISMUTH_C_SYMM
#undef BISMUTH_C_R2K
#endif

#define BISMUTH_F_TRMM(p,T) \
void p##trmm_(const char *side, const char *uplo, const char *trans, const char *diag, const bismuth_int *m, \
              const bismuth_int *n, const T *alpha, const T *a, const bismuth_int *lda, T *b, const bismuth_int *ldb);
#define BISMUTH_F_SYMM(fn,T) \
void fn##_(const char *side, const char *uplo, const bismuth_int *m, const bismuth_int *n, const T *alpha, const T *a, \
           const bismuth_int *lda, const T *b, const bismuth_int *ldb, const T *beta, T *c, const bismuth_int *ldc);
#define BISMUTH_F_R2K(fn,T,B) \
void fn##_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const T *alpha, const T *a, \
           const bismuth_int *lda, const T *b, const bismuth_int *ldb, const B *beta, T *c, const bismuth_int *ldc);
BISMUTH_F_TRMM(s,float)
BISMUTH_F_TRMM(d,double)
BISMUTH_F_TRMM(c,void)
BISMUTH_F_TRMM(z,void)
BISMUTH_F_SYMM(ssymm,float)
BISMUTH_F_SYMM(dsymm,double)
BISMUTH_F_SYMM(csymm,void)
BISMUTH_F_SYMM(zsymm,void)
BISMUTH_F_SYMM(chemm,void)
BISMUTH_F_SYMM(zhemm,void)
BISMUTH_F_R2K(ssyr2k,float,float)
BISMUTH_F_R2K(dsyr2k,double,double)
BISMUTH_F_R2K(csyr2k,void,void)
BISMUTH_F_R2K(zsyr2k,void,void)
BISMUTH_F_R2K(cher2k,void,float)
BISMUTH_F_R2K(zher2k,void,double)
void csyrk_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const void *alpha,
            const void *a, const bismuth_int *lda, const void *beta, void *c, const bismuth_int *ldc);
void zsyrk_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const void *alpha,
            const void *a, const bismuth_int *lda, const void *beta, void *c, const bismuth_int *ldc);
#undef BISMUTH_F_TRMM
#undef BISMUTH_F_SYMM
#undef BISMUTH_F_R2K

#ifdef __cplusplus
}
#endif
#endif
