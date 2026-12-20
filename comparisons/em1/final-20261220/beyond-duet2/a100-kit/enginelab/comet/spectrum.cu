// Alternate projection for the resident RTX experiment, not part of the solver.
#define project project_fp64
#include "projection.cu"
#undef project
#define ensure(ok)                                                                                           \
    do {                                                                                                     \
        if (!(ok)) {                                                                                         \
            fprintf(stderr, "failed at %d: %s\n", __LINE__, cudaGetErrorString(cudaGetLastError()));         \
            abort();                                                                                         \
        }                                                                                                    \
    } while (0)
using Byte = signed char;
constexpr int limbs = 6;
// 6*24^3*128^2 = 1,358,954,496, within signed INT32 even with same-sign terms.
struct Temp {
    Byte *a, *b;
    int *p;
    double *scale;
    int n;
    void init(int size) {
        if (n == size)
            return;
        ensure(!n);
        n = size;
        ensure(cudaMalloc(&a, size_t(200) * limbs * n) == cudaSuccess);
        ensure(cudaMalloc(&b, size_t(128) * limbs * n) == cudaSuccess);
        ensure(cudaMalloc(&p, size_t(200) * 128 * limbs * limbs * 4) == cudaSuccess);
        ensure(cudaMalloc(&scale, 264 * sizeof(double)) == cudaSuccess);
    }
};
static Temp tmp;
// Maximum binary exponent per complex column. Multipliers are powers of two.
__global__ void scales(int k, const double *a, const double *x, double *s) {
    int c = blockIdx.x;
    const auto *v = reinterpret_cast<const unsigned long long *>(c < 200 ? a + c * k : x + (c - 200) * k);
    unsigned m = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        m = max(m, unsigned(v[i] >> 52) & 2047u);
    __shared__ unsigned w[8];
    for (int d = 16; d; d /= 2)
        m = max(m, __shfl_xor_sync(~0, m, d));
    if ((threadIdx.x & 31) == 0)
        w[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < 8 ? w[threadIdx.x] : 0;
        for (int d = 4; d; d /= 2)
            m = max(m, __shfl_xor_sync(~0, m, d));
        if (!threadIdx.x)
            s[c] = m == 0 ? 1. : m < 1100 && m > 800 ? __longlong_as_double((2091ll - m) << 52) : NAN;
    }
}
// Encode six balanced radix-256 digits, highest first. Mantissa of 1.5*2^52+v
// gives the low 48 bits of round(v) for |v|<2^46, leaving room for carries.
__device__ __forceinline__ void digits(double v, double s, Byte *out, int stride) {
    auto u = __double_as_longlong(fma(v, s, 0x1.8p52));
    u = (u + 0x808080808080ll) ^ 0x808080808080ll;
#pragma unroll
    for (int i = 0; i < limbs; i++)
        out[i * stride] = Byte(u >> (8 * (5 - i)));
}
__global__ void pack_digits(int k, const double *a, const double *x, const double *s, Byte *A, Byte *X) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (i >= k)
        return;
    if (c < 200)
        digits(a[c * k + i], s[c], A + c * k + i, 200 * k);
    else {
        double f = x[(c - 200) * k + i];
        Byte *b = X + (c - 200) * k;
        digits(f, s[c], b + i, 128 * k);
        // Dotting (a_re,a_im) with (x_im,-x_re) gives Im(conj(a)*x).
        digits(i & 1 ? f : -f, s[c], b + 64 * k + (i ^ 1), 128 * k);
    }
}
__global__ void merge_digits(const int *p, const double *s, double2 *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 200 * 64)
        return;
    int a = i % 200, b = i / 200;
    double z[2];
#pragma unroll
    for (int l = 0; l < 2; l++) {
        double total = 0;
#pragma unroll
        for (int r = limbs - 1; r >= 0; r--) {
            double row = 0;
#pragma unroll
            for (int j = limbs - 1; j >= 0; j--)
                row = fma(row, 0x1p-8, double(p[(b + l * 64 + j * 128) * (200 * limbs) + r * 200 + a]));
            total = fma(total, 0x1p-8, row);
        }
        z[l] = total * (0x1p80 / (s[a] * s[200 + b]));
    }
    out[i] = make_double2(z[0], z[1]);
}
extern "C" void project(cublasHandle_t h, int n, int first, bool quda, double *xe, double *xo, double *basis,
                        double *gather, double *out) {
    int k = 6 * n * n * n;
    ensure(!quda && (n == 24 || n == 8));
    tmp.init(k);
    int one = 1, zero = 0;
    for (int t = 0; t < 2 * n; t++) {
        columns<false, false><<<(n * n * n * 16 + 255) / 256, 256>>>(n, t, first, xe, xo, gather);
        const double *a = basis + size_t(t) * k * 200;
        scales<<<264, 256>>>(k, a, gather, tmp.scale);
        pack_digits<<<dim3((k + 255) / 256, 264), 256>>>(k, a, gather, tmp.scale, tmp.a, tmp.b);
        ensure(cudaGetLastError() == cudaSuccess);
        auto status = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 200 * limbs, 128 * limbs, k, &one, tmp.a,
                                   CUDA_R_8I, k, tmp.b, CUDA_R_8I, k, &zero, tmp.p, CUDA_R_32I, 200 * limbs,
                                   CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (status) {
            fprintf(stderr, "GEMM %d\n", status);
            abort();
        }
        merge_digits<<<50, 256>>>(tmp.p, tmp.scale,
                                  reinterpret_cast<double2 *>(out) + (t * 800 + first) * 800);
    }
    ensure(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
}
