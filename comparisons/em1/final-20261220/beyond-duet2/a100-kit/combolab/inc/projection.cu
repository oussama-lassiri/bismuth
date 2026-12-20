#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <cstdio>

static void ensure(bool ok) {
    if (!ok) {
        fprintf(stderr, "GPU projection or source failure\n");
        abort();
    }
}

// One warp services two sites of 16 lanes. V is [time][vector][xyz][color][re/im].
// Generate and gather directly in each library's layout. No host spinor staging.
template <bool build, bool quda>
__global__ void columns(int n, int t, int first, double *even, double *odd, double *matrix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = i % 16, xyz = i / 16, v = n * n * n;
    if (xyz >= v)
        return;
    int z = xyz % n, y = (xyz / n) % n, x = xyz / (n * n);
    int parity = (x + y + z + t) & 1, h = n * v;
    int site = (((t * n + z) * n + y) * n + x) / 2;
    double *p = quda ? even + (j * 2 * h + parity * h + site) * 24
                     : (parity ? odd : even) + (site * 24 * 16 + j);
    constexpr int stride = quda ? 1 : 16;
    if (build) {
        int col = first + j;
        for (int k = 0; k < 6; k++)
            p[(6 * (col / 200) + k) * stride] = matrix[(col % 200 * v + xyz) * 6 + k];
    } else {
        for (int k = 0; k < 24; k++)
            matrix[((4 * j + k / 6) * v + xyz) * 6 + k % 6] = p[k * stride];
    }
}

extern "C" void form(int n, int t, int first, bool quda, double *be, double *bo, double *basis) {
    int v = n * n * n;
    size_t bytes = size_t(n) * v * 24 * 16 * sizeof(double);
    ensure(cudaMemset(be, 0, quda ? 2 * bytes : bytes) == cudaSuccess);
    if (!quda)
        ensure(cudaMemset(bo, 0, bytes) == cudaSuccess);
    auto src = basis + size_t(t) * v * 6 * 200;
    if (quda)
        columns<true, true><<<(v * 16 + 255) / 256, 256>>>(n, t, first, be, bo, src);
    else
        columns<true, false><<<(v * 16 + 255) / 256, 256>>>(n, t, first, be, bo, src);
    ensure(cudaGetLastError() == cudaSuccess);
    ensure(cudaDeviceSynchronize() == cudaSuccess);
}

extern "C" void project(cublasHandle_t handle, int n, int first, bool quda, double *xe, double *xo,
                        double *basis, double *gather, double *out) {
    const cuDoubleComplex one = {1, 0}, zero = {0, 0};
    int v = n * n * n;
    for (int t = 0; t < 2 * n; t++) {
        if (quda)
            columns<false, true><<<(v * 16 + 255) / 256, 256>>>(n, t, first, xe, xo, gather);
        else
            columns<false, false><<<(v * 16 + 255) / 256, 256>>>(n, t, first, xe, xo, gather);
        ensure(cudaGetLastError() == cudaSuccess);
        // 64 consecutive columns (lane,spin) give 16 full 800-element columns.
        auto a = (cuDoubleComplex *)basis + size_t(t) * v * 3 * 200;
        auto y = (cuDoubleComplex *)out + (size_t(t) * 800 + first) * 800;
        ensure(cublasZgemm(handle, CUBLAS_OP_C, CUBLAS_OP_N, 200, 64, 3 * v, &one, a, 3 * v,
                           (cuDoubleComplex *)gather, 3 * v, &zero, y,
                           200) == CUBLAS_STATUS_SUCCESS);
    }
    ensure(cudaDeviceSynchronize() == cudaSuccess);
}
