/* CUDA entry points of Bismuth (libdirac_gpu.so, libmeson_gpu.so). The CPU library does not export them. */
#ifndef BISMUTH_GPU_H
#define BISMUTH_GPU_H

#include <stddef.h>
#include <stdint.h>
#include "distill_series.h" /* DistillStats, dirac_gpu_distill_series and _strip */

#define BISMUTH_GPU_OK 0
#define BISMUTH_GPU_NOT_CONVERGED 1
#define BISMUTH_GPU_BAD_ARGUMENT (-1)
#define BISMUTH_GPU_CUDA_ERROR (-2)
#define BISMUTH_GPU_NOT_FINITE (-3) /* NaN or Inf; the GPU solvers then deliver zeros or a partial result */
#define BISMUTH_GPU_NO_MEMORY (-4) /* meson only; the Dirac calls report it as BISMUTH_GPU_CUDA_ERROR */
/* A context (and the meson cache) belongs to the CUDA device that was current when it was made. Calls that compute
   return this when another device is current; call the release and destroy functions with that device current too. */
#define BISMUTH_GPU_WRONG_DEVICE (-5)

#ifdef __cplusplus
extern "C" {
#endif
/* Meson table. Complex numbers are pairs of doubles, matrices are stored by columns. N is even, 2 <= N <= 65536.
   f, r: N x N complex. ds: 14 arrays of N doubles (0..6 go with f, 7..13 with r). hs: 28 complex (N/2) x (N/2)
   matrices (0..13 go with f, 14..27 with r). out: 21 x 21 complex, left untouched unless the call returns 0. */
int bismuth_gpu_meson(int N, const double *f, const double *r, const double *const *ds, const double *const *hs, double *out);
/* Frees the cached device memory, stream and cuBLAS handle; nothing else does, not the end of the process either.
   0, or the CUDA or cuBLAS code of the first failure. */
int meson_gpu_release(void);

/* Dirac solver. Sites are ordered even first: id = parity * half_vol + s. links12: [vol][4][12], the first two rows of
   each link. A Clover holds the two Hermitian 6 x 6 blocks of a site: real diagonals and the upper triangle by rows.
   fwd, bwd: [vol][4], s of the neighbour, below half_vol also where a hop is removed. twrap: [vol], bits 1, 2 flip the forward, backward time hop, 4 removes every
   hop, 8, 16 the forward, backward time hop. A spinor is 24 reals, spin x colour x (re, im); a block of R <= 32 of them
   is [half_vol][24][R], except [24][half_vol] with prec_mode 2 (R = 1). Solvers return 0, 1, -1, -2, -3 or -5. */
struct Clover32 { float d[2][6]; float u[2][15][2]; };
struct Clover64 { double d[2][6]; double u[2][15][2]; };
struct DiracMgCtx;
struct DiracGpuCtx *dirac_gpu_create(int lt, int lx, int ly, int lz, const float *links12_f32, const struct Clover32 *cl_f32,
    const struct Clover32 *cl_inv_f32, const double *links12_f64, const struct Clover64 *cl_f64, const struct Clover64 *cl_inv_f64,
    const int *fwd, const int *bwd, const uint8_t *twrap); /* NULL on failure */
void dirac_gpu_destroy(struct DiracGpuCtx *ctx);
void dirac_gpu_release_workspace(struct DiracGpuCtx *ctx);
void *dirac_gpu_alloc_pinned(size_t bytes);
void dirac_gpu_free_pinned(void *p);
int dirac_gpu_bench_schur(struct DiracGpuCtx *ctx, int R, int prec_mode, int iters, const float *x, float *y, double *ms_per_op);
int dirac_gpu_solve_schur_f64(struct DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, const double *bt,
    double *xe, int *matvecs, int *restarts, double *gpu_ms);
int dirac_gpu_solve_full_f64(struct DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, const double *be,
    const double *bo, double *xe, double *xo, double *max_res, int *matvecs, int *restarts, double *gpu_ms);
/* dirac_gpu_solve_full_f64 with a second solver in front, "Duet2": half precision polynomial corrections, 16 right-hand
   sides wide, double precision defects. A right-hand side it does not bring within tol goes to the solver of
   dirac_gpu_solve_full_f64, from the iterate reached if that is better than zero; *fallbacks counts those. max_res and the
   return value come from the double precision residual of the full equation at the x handed back. prec_mode selects the
   arithmetic of the fallback and, as above, the layout. max_iters bounds the applications of Duet2 to each block of
   up to 16 right-hand sides, and then those of the fallback, which solves all R at once, makes applications in pairs and can
   exceed an odd limit by one. *matvecs adds up all of these, so it can be several times max_iters. The first call builds tables that the context keeps, the
   workspace holds at least 16 right-hand sides, and the first fallback allocates room for one more solution. After BISMUTH_GPU_CUDA_ERROR the outputs hold nothing;
   the context can be used again unless CUDA itself cannot, in which case every further call returns that error too.
   Policy: with K = (A_ee^-1 D_eo)(A_oo^-1 D_oe) one correction starts from S = b', repeats S = b' + K (a K S + (1 - a) S)
   and adds (1 + a K) S to x. Each repetition is a pair of applications, and the end counts as one more; there are at most
   cap pairs, and never more than 1000. rate is the drop of the
   residual expected per pair, as a natural logarithm. A larger a converges faster on light quarks and diverges beyond a
   limit that depends on the field and mass. Duet2 ends a block after a first correction that gains less than half of what
   the policy promises, of which no more than 6.6 counts, after any later one that gains nothing, and after 20. Values <= 0, or a NULL policy, mean the library's defaults, which are not tuned to any field. */
struct DiracDuetPolicy { double a; int cap; double rate; };
int dirac_gpu_solve_duet_f64(struct DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, const double *be,
    const double *bo, double *xe, double *xo, double *max_res, int *matvecs, int *restarts, double *gpu_ms,
    const struct DiracDuetPolicy *policy, int *fallbacks);
/* batches[k] = even half then odd half, for b and for x. */
int dirac_gpu_solve_stream_f64(struct DiracGpuCtx *ctx, int n_batches, int R, int prec_mode, double tol, int max_iters,
    const double *const *b_batches, double *const *x_batches, double *max_res, double *total_ms);
int dirac_gpu_distill_slice(struct DiracGpuCtx *ctx, int start, int nev, int batch, int precision, double tol, int iters,
    const double *basis, double *output, double *max_res, double *total_ms);
struct DiracMgCtx *dirac_gpu_mg_setup(struct DiracGpuCtx *ctx, int setup_iters, uint64_t seed, double *ms); /* NULL on failure */
void dirac_gpu_mg_destroy(struct DiracMgCtx *mg);
double dirac_gpu_mg_check_g5(struct DiracMgCtx *mg); /* NaN on failure */
int dirac_gpu_mg_apply_vcycle_test(struct DiracMgCtx *mg, int R, int coarse_iters, int smooth_deg, const float *re, float *ze, double *ms);
int dirac_gpu_mg_solve_schur_f64(struct DiracMgCtx *mg, int R, int coarse_iters, int smooth_deg, double tol, int max_iters,
    const double *bt, double *xe, int *iters, int *restarts, double *ms, double *max_res);
#ifdef __cplusplus
}
#endif
#endif
