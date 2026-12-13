// Generalized arbitrary-even-N fused double-complex meson contraction engine for RTX 5080.
// Supports any even N >= 2 (600, 800, 1000, 1300, 1600, 2048), 21x21 bank (7 Diag, 7 Cross, 7 Paired),
// automatic 4M Stage-1 fallback under Re/Im scale imbalance, 4M-FMA fused trace cells, and Neumaier reduction.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>
using Z = cuDoubleComplex; static constexpr int M = 21;
#define OK(c) do{int s=(c);if(s){fprintf(stderr,"CUDA err %d line %d: %s\n",s,__LINE__,#c);abort();}}while(0)
template<class T> static void dalloc(T *&p, size_t n){ OK(cudaMalloc(&p, n * sizeof(T))); }
__global__ void planes(const Z *x, double *out, size_t len, int H, int S, bool stack) {
    size_t i = (size_t)blockDim.x * blockIdx.x + threadIdx.x; if (i >= 2 * len) return;
    Z v = x[i]; size_t u = i % len, hh = (size_t)H * H;
    size_t j = 3 * len * (i / len) + (stack ? (u % H) + (size_t)H * (u / hh) + (size_t)S * ((u / H) % H) : u);
    out[j] = v.x; out[j + len] = v.y; out[j + 2 * len] = v.x + v.y;
}
__global__ void reorder(const Z *x, Z *out, size_t AL, int H, int S) {
    size_t i = (size_t)blockDim.x * blockIdx.x + threadIdx.x; if (i >= 2 * AL) return;
    size_t u = i % AL, hh = (size_t)H * H;
    out[(i / AL) * AL + (u % H) + (size_t)H * (u / hh) + (size_t)S * ((u / H) % H)] = x[i];
}
template<bool P3M> __global__ void join(const Z *x, const double *d, const Z *tmp, const double *t, Z *out, int N, int H, int S, size_t L, size_t P) {
    __shared__ Z tile[32][33];
    int op = blockIdx.z % M, bank = blockIdx.z / M, i = blockIdx.x * 32 + threadIdx.x, j = blockIdx.y * 32 + threadIdx.y;
    for (int q = 0; q < 32; q += 8) {
        Z v = {0.0, 0.0};
        if (i < N && j + q < N) {
            if (op < 7) { Z a = x[bank * L + i + (size_t)(j + q) * N]; double b = d[(bank * 7 + op) * N + i]; v = {a.x * b, a.y * b}; }
            else {
                int r = op < 14 ? (i + H) % N : i; size_t ix = (size_t)r + (size_t)(j + q) * N, pos = (size_t)(op - 7) * H + (ix % H) + (size_t)S * (ix / H);
                if (P3M) { size_t a = (size_t)(bank * 3) * P + pos; v = {t[a] - t[a + P], (t[a + 2 * P] - t[a]) - t[a + P]}; } else v = tmp[bank * P + pos];
                if (op < 14 && i >= H) v = {-v.x, -v.y};
            }
            if (!bank) out[op * L + i + (size_t)(j + q) * N] = v;
        }
        if (bank) tile[threadIdx.y + q][threadIdx.x] = v;
    }
    if (bank) { __syncthreads(); int tx = blockIdx.y * 32 + threadIdx.x;
        for (int q = 0; q < 32; q += 8) { int ty = blockIdx.x * 32 + threadIdx.y + q;
            if (tx < N && ty < N) out[(M + op) * L + tx + (size_t)N * ty] = tile[threadIdx.x][threadIdx.y + q]; } }
}
__global__ void cells(const Z *__restrict__ bank, Z *__restrict__ part, size_t L, int B, size_t K) {
    constexpr int G = 3, D = M / G; int lane = threadIdx.x & 31, unit = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (unit >= B * D * D) return;
    int i = G * (unit % D), j = G * (unit / D % D), piece = unit / (D * D);
    size_t q0 = (size_t)piece * K, q1 = q0 + K < L ? q0 + K : L; Z acc[G][G] = {};
    for (size_t q = q0 + lane; q < q1; q += 32) {
        Z a[G], b[G]; for (int p = 0; p < G; p++) { a[p] = bank[(i + p) * L + q]; b[p] = bank[(M + j + p) * L + q]; }
        for (int r = 0; r < G; r++) for (int c = 0; c < G; c++) {
            acc[r][c].x = __fma_rn(a[r].x, b[c].x, acc[r][c].x); acc[r][c].y = __fma_rn(a[r].x, b[c].y, acc[r][c].y);
            acc[r][c].x = __fma_rn(-a[r].y, b[c].y, acc[r][c].x); acc[r][c].y = __fma_rn(a[r].y, b[c].x, acc[r][c].y);
        }
    }
    for (int c = 0; c < G; c++) for (int r = 0; r < G; r++) {
        Z v = acc[r][c]; for (int s = 16; s; s >>= 1) { v.x += __shfl_down_sync(0xffffffff, v.x, s); v.y += __shfl_down_sync(0xffffffff, v.y, s); }
        if (!lane) part[piece * M * M + (j + c) * M + i + r] = v;
    }
}
__global__ void finish(Z *o, const Z *sum, int B) {
    int i = threadIdx.x; if (i >= M * M) return;
    double sx = 0, cx = 0, sy = 0, cy = 0;
    for (int b = 0; b < B; b++) { Z u = sum[b * M * M + i];
        double tx = sx + u.x; cx += fabs(sx) >= fabs(u.x) ? (sx - tx) + u.x : (u.x - tx) + sx; sx = tx;
        double ty = sy + u.y; cy += fabs(sy) >= fabs(u.y) ? (sy - ty) + u.y : (u.y - ty) + sy; sy = ty; }
    o[i] = {-(sx + cx), -(sy + cy)};
}
static bool host_imbal(const Z *x, size_t n) {
    double mr = 0, mi = 0;
    for (size_t i = 0; i < n; i++) { double a = fabs(x[i].x), b = fabs(x[i].y); if (a > mr) mr = a; if (b > mi) mi = b; }
    return mr > 0 && mi > 0 && (mr > 1e6 * mi || mi > 1e6 * mr);
}
struct GpuCtx {
    cublasHandle_t h = nullptr; cudaStream_t st = nullptr; int cap_n = 0;
    Z *x = nullptr, *a = nullptr, *bank = nullptr, *part = nullptr, *out = nullptr;
    double *d = nullptr, *pa = nullptr, *px = nullptr, *pr = nullptr;
    void release() {
        for (void *p : {(void*)x,(void*)d,(void*)a,(void*)bank,(void*)out,(void*)part,(void*)pa,(void*)px,(void*)pr}) if (p) cudaFree(p);
        x = a = bank = part = out = nullptr; d = pa = px = pr = nullptr; cap_n = 0;
    }
    void ensure(int N) {
        if (!h) { OK(cublasCreate(&h)); OK(cudaStreamCreate(&st)); OK(cublasSetStream(h, st)); }
        if (N <= cap_n) return;
        release();
        int H = N / 2, S = 14 * H; size_t L = (size_t)N * N, AL = (size_t)S * H, P = 14 * L;
        dalloc(x, 2 * L); dalloc(d, 14 * (size_t)N); dalloc(a, 2 * AL); dalloc(bank, 2 * M * L);
        dalloc(out, M * M); dalloc(part, 256 * M * M); dalloc(pa, 6 * AL); dalloc(px, 6 * L); dalloc(pr, 6 * P); cap_n = N;
    }
    ~GpuCtx() { release(); if (st) cudaStreamDestroy(st); if (h) cublasDestroy(h); }
};
extern "C" void bismuth_gpu_meson(int N, const Z *f, const Z *r, const double *const *ds, const Z *const *hs, Z *out) {
    static GpuCtx g; g.ensure(N);
    int H = N / 2, S = 14 * H; size_t L = (size_t)N * N, AL = (size_t)S * H, P = 14 * L;
    int B = (int)((L + 4095) / 4096); B = B < 1 ? 1 : (B > 256 ? 256 : B); size_t K = (L + B - 1) / B;
    bool use4m = host_imbal(f, L) || host_imbal(r, L);
    for (int j = 0; !use4m && j < 28; j++) use4m = host_imbal(hs[j], (size_t)H * H);
    OK(cudaMemcpyAsync(g.x, f, L * sizeof(Z), cudaMemcpyHostToDevice, g.st));
    OK(cudaMemcpyAsync(g.x + L, r, L * sizeof(Z), cudaMemcpyHostToDevice, g.st));
    for (int j = 0; j < 14; j++) OK(cudaMemcpyAsync(g.d + (size_t)j * N, ds[j], N * sizeof(double), cudaMemcpyHostToDevice, g.st));
    for (int j = 0; j < 28; j++) OK(cudaMemcpyAsync(g.a + (size_t)j * H * H, hs[j], (size_t)H * H * sizeof(Z), cudaMemcpyHostToDevice, g.st));
    dim3 jg((N + 31) / 32, (N + 31) / 32, 2 * M), jb(32, 8);
    if (!use4m) {
        const double u = 1.0, v = 0.0;
        planes<<<(2 * AL + 255) / 256, 256, 0, g.st>>>(g.a, g.pa, AL, H, S, true);
        planes<<<(2 * L + 255) / 256, 256, 0, g.st>>>(g.x, g.px, L, H, S, false);
        OK(cublasDgemmStridedBatched(g.h, CUBLAS_OP_N, CUBLAS_OP_N, S, 2 * N, H, &u, g.pa, S, AL, g.px, H, L, &v, g.pr, S, P, 6));
        join<true><<<jg, jb, 0, g.st>>>(g.x, g.d, nullptr, g.pr, g.bank, N, H, S, L, P);
    } else {
        const Z one = {1.0, 0.0}, zero = {0.0, 0.0};
        Z *wide = reinterpret_cast<Z*>(g.pa), *raw = reinterpret_cast<Z*>(g.pr);
        reorder<<<(2 * AL + 255) / 256, 256, 0, g.st>>>(g.a, wide, AL, H, S);
        for (int b = 0; b < 2; b++) OK(cublasZgemm(g.h, CUBLAS_OP_N, CUBLAS_OP_N, S, 2 * N, H, &one, wide + b * AL, S, g.x + b * L, H, &zero, raw + b * P, S));
        join<false><<<jg, jb, 0, g.st>>>(g.x, g.d, raw, nullptr, g.bank, N, H, S, L, P);
    }
    cells<<<(B * 49 + 3) / 4, 128, 0, g.st>>>(g.bank, g.part, L, B, K);
    finish<<<1, 448, 0, g.st>>>(g.out, g.part, B);
    OK(cudaMemcpyAsync(out, g.out, M * M * sizeof(Z), cudaMemcpyDeviceToHost, g.st));
    OK(cudaStreamSynchronize(g.st));
}
