/* CUDA entry points of Bismuth (libdirac_gpu.so, libmeson_gpu.so). The CPU library does not export them. */
#ifndef BISMUTH_GPU_H
#define BISMUTH_GPU_H

#define BISMUTH_GPU_OK 0
#define BISMUTH_GPU_BAD_ARGUMENT (-1)
#define BISMUTH_GPU_CUDA_ERROR (-2)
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
/* Frees the cached device memory, stream and cuBLAS handle. 0, or the CUDA or cuBLAS code of the first failure. */
int meson_gpu_release(void);
#ifdef __cplusplus
}
#endif
#endif
