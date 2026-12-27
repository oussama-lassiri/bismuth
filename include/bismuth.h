#ifndef BISMUTH_H
#define BISMUTH_H
/* Takes the place of cblas.h: programs that keep to the CBLAS standard compile with this one alone, and a cblas.h or
 * f77blas.h included later is skipped. Of OpenBLAS's additions it leaves out the complex types, such as
 * openblas_complex_double, and the bfloat16 and float16 functions. openblas_setaffinity and openblas_getaffinity are
 * declared on Linux if _GNU_SOURCE is defined before any system header.
 * A vendor's lapacke.h declares more than Bismuth has; include it before this header. */
#ifdef OPENBLAS_F77BLAS_H
#error "bismuth.h declares the Fortran BLAS itself: leave out f77blas.h or include it after bismuth.h"
#endif
#include <stddef.h>
#include "bismuth_int.h"
#ifdef __cplusplus
extern "C" {
#endif
#ifndef CBLAS_H
#define CBLAS_INDEX size_t
typedef bismuth_int blasint;
typedef enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 } CBLAS_ORDER;
typedef CBLAS_ORDER CBLAS_LAYOUT;
typedef enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113, CblasConjNoTrans = 114 } CBLAS_TRANSPOSE;
typedef enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 } CBLAS_UPLO;
typedef enum CBLAS_DIAG { CblasNonUnit = 131, CblasUnit = 132 } CBLAS_DIAG;
typedef enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 } CBLAS_SIDE;
void cblas_dgemm(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, double alpha, const double *a, bismuth_int lda, const double *b, bismuth_int ldb, double beta, double *c, bismuth_int ldc);
void cblas_sgemm(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, float alpha, const float *a, bismuth_int lda, const float *b, bismuth_int ldb, float beta, float *c, bismuth_int ldc);
void cblas_zgemm(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, const void *b, bismuth_int ldb, const void *beta, void *c, bismuth_int ldc);
void cblas_cgemm(int order, int ta, int tb, bismuth_int m, bismuth_int n, bismuth_int k, const void *alpha, const void *a, bismuth_int lda, const void *b, bismuth_int ldb, const void *beta, void *c, bismuth_int ldc);
void cblas_dtrsm(int order, int side, int uplo, int ta, int diag, bismuth_int m, bismuth_int n, double alpha, const double *a, bismuth_int lda, double *b, bismuth_int ldb);
void cblas_strsm(int order, int side, int uplo, int ta, int diag, bismuth_int m, bismuth_int n, float alpha, const float *a, bismuth_int lda, float *b, bismuth_int ldb);
void cblas_dsyrk(int order, int uplo, int trans, bismuth_int n, bismuth_int k, double alpha, const double *a, bismuth_int lda, double beta, double *c, bismuth_int ldc);
void cblas_ssyrk(int order, int uplo, int trans, bismuth_int n, bismuth_int k, float alpha, const float *a, bismuth_int lda, float beta, float *c, bismuth_int ldc);
void cblas_ctrsm(int order, int side, int uplo, int ta, int diag, bismuth_int m, bismuth_int n, const void *alpha, const void *a, bismuth_int lda, void *b, bismuth_int ldb);
void cblas_ztrsm(int order, int side, int uplo, int ta, int diag, bismuth_int m, bismuth_int n, const void *alpha, const void *a, bismuth_int lda, void *b, bismuth_int ldb);
void cblas_cherk(int order, int uplo, int trans, bismuth_int n, bismuth_int k, float alpha, const void *a, bismuth_int lda, float beta, void *c, bismuth_int ldc);
void cblas_zherk(int order, int uplo, int trans, bismuth_int n, bismuth_int k, double alpha, const void *a, bismuth_int lda, double beta, void *c, bismuth_int ldc);
#endif
void openblas_set_num_threads(int threads);
void goto_set_num_threads(int threads);
/* Limits only the calling thread and returns the limit it had. That stays so until the thread calls this again or
 * openblas_set_num_threads, which sets the limit of all threads without one of their own, and of its caller. */
int openblas_set_num_threads_local(int threads);
int openblas_get_num_threads(void);
int openblas_get_num_procs(void);
int openblas_get_parallel(void);
#ifndef CBLAS_H
const char *openblas_get_config(void);
const char *openblas_get_corename(void);
#endif
void openblas_set_num_threads_(const int *threads);
int openblas_get_num_threads_(void);
int openblas_get_num_procs_(void);
int openblas_get_parallel_(void);
void dgemm_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const double *alpha, const double *a, const bismuth_int *lda, const double *b, const bismuth_int *ldb, const double *beta, double *c, const bismuth_int *ldc);
void sgemm_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const float *alpha, const float *a, const bismuth_int *lda, const float *b, const bismuth_int *ldb, const float *beta, float *c, const bismuth_int *ldc);
void zgemm_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const void *b, const bismuth_int *ldb, const void *beta, void *c, const bismuth_int *ldc);
void cgemm_(const char *ta, const char *tb, const bismuth_int *m, const bismuth_int *n, const bismuth_int *k, const void *alpha, const void *a, const bismuth_int *lda, const void *b, const bismuth_int *ldb, const void *beta, void *c, const bismuth_int *ldc);
void dtrsm_(const char *side, const char *uplo, const char *ta, const char *diag, const bismuth_int *m, const bismuth_int *n, const double *alpha, const double *a, const bismuth_int *lda, double *b, const bismuth_int *ldb);
void strsm_(const char *side, const char *uplo, const char *ta, const char *diag, const bismuth_int *m, const bismuth_int *n, const float *alpha, const float *a, const bismuth_int *lda, float *b, const bismuth_int *ldb);
void ctrsm_(const char *side, const char *uplo, const char *ta, const char *diag, const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb);
void ztrsm_(const char *side, const char *uplo, const char *ta, const char *diag, const bismuth_int *m, const bismuth_int *n, const void *alpha, const void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb);
void dsyrk_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const double *alpha, const double *a, const bismuth_int *lda, const double *beta, double *c, const bismuth_int *ldc);
void ssyrk_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const float *alpha, const float *a, const bismuth_int *lda, const float *beta, float *c, const bismuth_int *ldc);
void cherk_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const float *alpha, const void *a, const bismuth_int *lda, const float *beta, void *c, const bismuth_int *ldc);
void zherk_(const char *uplo, const char *trans, const bismuth_int *n, const bismuth_int *k, const double *alpha, const void *a, const bismuth_int *lda, const double *beta, void *c, const bismuth_int *ldc);
#ifndef LAPACK_H
void dgetrf_(const bismuth_int *m, const bismuth_int *n, double *a, const bismuth_int *lda, bismuth_int *ipiv, bismuth_int *info);
void dgetrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const double *a, const bismuth_int *lda, const bismuth_int *ipiv, double *b, const bismuth_int *ldb, bismuth_int *info);
void dgetri_(const bismuth_int *n, double *a, const bismuth_int *lda, const bismuth_int *ipiv, double *work, const bismuth_int *lwork, bismuth_int *info);
void dgesv_(const bismuth_int *n, const bismuth_int *nrhs, double *a, const bismuth_int *lda, bismuth_int *ipiv, double *b, const bismuth_int *ldb, bismuth_int *info);
void sgetrf_(const bismuth_int *m, const bismuth_int *n, float *a, const bismuth_int *lda, bismuth_int *ipiv, bismuth_int *info);
void sgetrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const float *a, const bismuth_int *lda, const bismuth_int *ipiv, float *b, const bismuth_int *ldb, bismuth_int *info);
void sgetri_(const bismuth_int *n, float *a, const bismuth_int *lda, const bismuth_int *ipiv, float *work, const bismuth_int *lwork, bismuth_int *info);
void sgesv_(const bismuth_int *n, const bismuth_int *nrhs, float *a, const bismuth_int *lda, bismuth_int *ipiv, float *b, const bismuth_int *ldb, bismuth_int *info);
void dpotrf_(const char *uplo, const bismuth_int *n, double *a, const bismuth_int *lda, bismuth_int *info);
void dpotrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const double *a, const bismuth_int *lda, double *b, const bismuth_int *ldb, bismuth_int *info);
void dpotri_(const char *uplo, const bismuth_int *n, double *a, const bismuth_int *lda, bismuth_int *info);
void spotrf_(const char *uplo, const bismuth_int *n, float *a, const bismuth_int *lda, bismuth_int *info);
void spotrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const float *a, const bismuth_int *lda, float *b, const bismuth_int *ldb, bismuth_int *info);
void spotri_(const char *uplo, const bismuth_int *n, float *a, const bismuth_int *lda, bismuth_int *info);
void dposv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, double *a, const bismuth_int *lda, double *b, const bismuth_int *ldb, bismuth_int *info);
void sposv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, float *a, const bismuth_int *lda, float *b, const bismuth_int *ldb, bismuth_int *info);
void cpotrf_(const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda, bismuth_int *info);
void cpotrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb, bismuth_int *info);
void cpotri_(const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda, bismuth_int *info);
void cposv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb, bismuth_int *info);
void zpotrf_(const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda, bismuth_int *info);
void zpotrs_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, const void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb, bismuth_int *info);
void zpotri_(const char *uplo, const bismuth_int *n, void *a, const bismuth_int *lda, bismuth_int *info);
void zposv_(const char *uplo, const bismuth_int *n, const bismuth_int *nrhs, void *a, const bismuth_int *lda, void *b, const bismuth_int *ldb, bismuth_int *info);
void cgetrf_(const bismuth_int *m, const bismuth_int *n, void *a, const bismuth_int *lda, bismuth_int *ipiv, bismuth_int *info);
void cgetrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const void *a, const bismuth_int *lda, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void cgetri_(const bismuth_int *n, void *a, const bismuth_int *lda, const bismuth_int *ipiv, void *work, const bismuth_int *lwork, bismuth_int *info);
void cgesv_(const bismuth_int *n, const bismuth_int *nrhs, void *a, const bismuth_int *lda, bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void zgetrf_(const bismuth_int *m, const bismuth_int *n, void *a, const bismuth_int *lda, bismuth_int *ipiv, bismuth_int *info);
void zgetrs_(const char *trans, const bismuth_int *n, const bismuth_int *nrhs, const void *a, const bismuth_int *lda, const bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
void zgetri_(const bismuth_int *n, void *a, const bismuth_int *lda, const bismuth_int *ipiv, void *work, const bismuth_int *lwork, bismuth_int *info);
void zgesv_(const bismuth_int *n, const bismuth_int *nrhs, void *a, const bismuth_int *lda, bismuth_int *ipiv, void *b, const bismuth_int *ldb, bismuth_int *info);
#endif
/* Lattice Dirac solver: D x = b for the Wilson-Clover operator (openQCD chiral basis) on lt*lx*ly*lz sites, each even and >= 2.
   D psi(x) = (4+m0) psi(x) - c_sw/2 sum_{mu<nu} [gamma_mu,gamma_nu]/2 F_munu(x) psi(x)
              - 1/2 sum_mu [(1-gamma_mu) U_mu(x) psi(x+mu) + (1+gamma_mu) U_mu(x-mu)^H psi(x-mu)]
   F_munu is the clover average (Q - Q^H)/8 of the four plaquettes Q; mu = 0,1,2,3 means t,x,y,z.
   gamma_mu = [[0, e_mu], [e_mu^H, 0]] in 2x2 spin blocks, e_0 = -1 and e_k = -i sigma_k.
   Sites are in the order site = ((t*lx + x)*ly + y)*lz + z, so t is slowest and z fastest. Complex numbers are (re, im) pairs.
   links18_lex: lt*lx*ly*lz*4*18 doubles, U_mu(site)[row][col] at ((site*4 + mu)*9 + row*3 + col)*2. The array is copied.
   The library applies the antiperiodic time boundary itself (space is periodic): do not put that sign into the links.
   NULL links mean unit links, the free field. Links must be SU(3): an entry off by at most 1e-5 (single precision or six
   printed digits) is projected away; setup returns NULL for anything further off, or NaN. It also returns NULL for an odd
   or small dimension, a non-finite m0 or c_sw, and a singular clover block. */
typedef struct BismuthDirac BismuthDirac;
BismuthDirac *bismuth_dirac_setup(int lt, int lx, int ly, int lz, double m0, double c_sw, const double *links18_lex);
/* rhs_lex, sol_lex: nrhs*lt*lx*ly*lz*24 doubles, [column][site][spin 4][colour 3][re, im]; they may be the same array.
   Returns 0 if every column has |D x - b| <= tol |b| (checked in double precision), 1 if not (a column that
   misses tol then holds the best iterate found, never one worse than x = 0), -1 on an internal failure
   and -2 for a bad argument (NULL, nrhs <= 0, max_iters <= 0, tol not positive and finite). -1 and -2 write nothing.
   max_iters bounds BiCGStab iterations of up to two operator applications each. out_iters counts applications (one covers
   the whole batch): at most 2*max_iters and at most max_iters+200. A solve also stops when 10000 applications have halved no
   column's residual. out_max_res is the worst column's relative residual; which columns failed is not reported. A column
   holding NaN or Inf comes back as zero and makes it NaN (result 1); the other columns are still solved.
   out_iters and out_max_res may be NULL. Memory per site: setup about 3100 bytes (2500 stay with the operator), solve about 1000 to 1300 per
   column (1900 for a single column). Setup returns NULL and the solve -1 when the system refuses slightly more at once. */
int bismuth_dirac_solve_mrhs(const BismuthDirac *op, int nrhs, const double *rhs_lex, double *sol_lex, double tol, int max_iters, int *out_iters, double *out_max_res);
/* bismuth_dirac_solve_mrhs with a solver that is usually faster for many columns (BENCHLOG.md, row 285): the same
   arguments, arrays and return codes, and every returned column is checked the same way. On x86-64 Linux with
   AVX2 and FMA, lattices with lt >= 8 are solved eight columns at a time by the Duet solver. What it cannot bring to
   tol goes on to BiCGStab, as do all other lattices and processors and columns holding NaN or Inf; how many columns did
   is not reported here (in Rust: solve_mrhs_fast). Duet uses at most one thread per core and no more than the library
   may, and they have ended when the call returns. They wait for each other, so other programs on their cores can make
   this slower than bismuth_dirac_solve_mrhs, most of all without hyperthreading. max_iters bounds Duet to 2*max_iters
   operator applications per group of eight, and to a limit of its own, and then BiCGStab in full, which may run twice
   for a column. out_iters adds up the applications of all of these, so it can exceed 2*max_iters. A column that misses
   tol holds the best of the answers that these solvers ended with, never one worse than x = 0. Duet needs about 5000
   bytes per site besides the operator and the columns; if the system refuses them, BiCGStab solves. While BiCGStab
   corrects or replaces an answer, the call takes up to 1700 bytes per site and column, 700 per site, and 64 KB, and as
   much for one or two columns as for three. */
int bismuth_dirac_solve_mrhs_fast(const BismuthDirac *op, int nrhs, const double *rhs_lex, double *sol_lex, double tol, int max_iters, int *out_iters, double *out_max_res);
void bismuth_dirac_destroy(BismuthDirac *op);
size_t bismuth_trim_scratch(void);
/* Solves A X = B for a sparse n x n matrix without tuning. Row i owns the entries start[i]..start[i+1]-1 of col and val.
   start and col count from 0 or from 1, whichever start[0] is; repeated entries add up. B and X are stored by columns.
   Returns 0 if every column has |b - A x| <= tol |b|, 1 if not (X is then the best found; out_max_res says how good it is),
   and -i if argument i is wrong. out_steps and out_max_res may be NULL. Complex numbers are pairs of doubles. */
int bismuth_dsparse_solve(bismuth_int n, bismuth_int nrhs, const bismuth_int *start, const bismuth_int *col, const double *val, const double *b, bismuth_int ldb, double *x, bismuth_int ldx, double tol, bismuth_int max_steps, bismuth_int *out_steps, double *out_max_res);
int bismuth_zsparse_solve(bismuth_int n, bismuth_int nrhs, const bismuth_int *start, const bismuth_int *col, const void *val, const void *b, bismuth_int ldb, void *x, bismuth_int ldx, double tol, bismuth_int max_steps, bismuth_int *out_steps, double *out_max_res);
#ifdef __cplusplus
}
#endif
#include "bismuth_level1.h"
#include "bismuth_threads.h"
#include "bismuth_diagnostic.h"
#include "bismuth_rotation.h"
#include "bismuth_vector_extensions.h"
#include "bismuth_level2.h"
#include "bismuth_structured.h"
#include "bismuth_level2_compact.h"
#include "bismuth_level3.h"
#include "bismuth_gemm_extensions.h"
#include "bismuth_extensions.h"
#include "bismuth_tridiagonal.h"
#include "bismuth_band_lu.h"
#include "bismuth_svd.h"
#include "bismuth_geev.h"
#include "bismuth_eigen.h"
#include "bismuth_indefinite.h"
#include "bismuth_condition.h"
#include "bismuth_generalized_eigen.h"
#include "bismuth_lapacke.h"
#ifndef LAPACK_H
#include "bismuth_orthogonal.h"
#endif
#ifndef CBLAS_H
#define CBLAS_H
#endif
#define OPENBLAS_F77BLAS_H
#endif
