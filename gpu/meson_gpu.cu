// Generalized arbitrary-even-N fused double-complex meson contraction engine for RTX 5080.
// Supports any even N >= 2 (600, 800, 1000, 1300, 1600, 2048), 21x21 bank (7 Diag, 7 Cross, 7 Paired),
// automatic 4M Stage-1 fallback under Re/Im scale imbalance, 4M-FMA fused trace cells, and Neumaier reduction.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "bismuth_gpu.h"
using Z = cuDoubleComplex; static constexpr int M = 21;
static int code(cudaError_t e) { return e == cudaSuccess ? BISMUTH_GPU_OK : e == cudaErrorMemoryAllocation ? BISMUTH_GPU_NO_MEMORY : BISMUTH_GPU_CUDA_ERROR; }
static int code(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS ? BISMUTH_GPU_OK : s == CUBLAS_STATUS_ALLOC_FAILED ? BISMUTH_GPU_NO_MEMORY : BISMUTH_GPU_CUDA_ERROR; }
#define OK(c) do{if(int s=code(c)){fprintf(stderr,"CUDA error %d at line %d: %s\n",s,__LINE__,#c);return s;}}while(0) // returns, never aborts
template<class T> static cudaError_t dalloc(T *&p, size_t n){ return cudaMalloc(&p, n * sizeof(T)); }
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
__device__ __forceinline__ void two_sum(double &hi, double &lo, double v) {
    double s = hi + v;
    if (isfinite(s)) { double bv = s - hi; lo += (hi - (s - bv)) + (v - bv); }
    hi = s;
}
template<bool Exact> __global__ void cells(const Z *__restrict__ bank, Z *__restrict__ part, size_t L, int B, size_t K) {
    constexpr int G = 3, D = M / G; int lane = threadIdx.x & 31, unit = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (unit >= B * D * D) return;
    int i = G * (unit % D), j = G * (unit / D % D), piece = unit / (D * D);
    size_t q0 = (size_t)piece * K, q1 = q0 + K < L ? q0 + K : L;
    Z acc[G][G] = {}, err[G][G] = {};
    for (size_t q = q0 + lane; q < q1; q += 32) {
        Z a[G], b[G]; for (int p = 0; p < G; p++) { a[p] = bank[(i + p) * L + q]; b[p] = bank[(M + j + p) * L + q]; }
        for (int r = 0; r < G; r++) for (int c = 0; c < G; c++) {
            if constexpr (Exact) {
                two_sum(acc[r][c].x, err[r][c].x, a[r].x * b[c].x); two_sum(acc[r][c].x, err[r][c].x, -a[r].y * b[c].y);
                two_sum(acc[r][c].y, err[r][c].y, a[r].x * b[c].y); two_sum(acc[r][c].y, err[r][c].y,  a[r].y * b[c].x);
            } else {
                acc[r][c].x = __fma_rn(a[r].x, b[c].x, acc[r][c].x); acc[r][c].y = __fma_rn(a[r].x, b[c].y, acc[r][c].y);
                acc[r][c].x = __fma_rn(-a[r].y, b[c].y, acc[r][c].x); acc[r][c].y = __fma_rn(a[r].y, b[c].x, acc[r][c].y);
            }
        }
    }
    for (int c = 0; c < G; c++) for (int r = 0; r < G; r++) {
        double hx = acc[r][c].x, lx = err[r][c].x, hy = acc[r][c].y, ly = err[r][c].y;
        for (int s = 16; s; s >>= 1) {
            double ohx = __shfl_down_sync(0xffffffff, hx, s), ohy = __shfl_down_sync(0xffffffff, hy, s);
            if constexpr (Exact) {
                double olx = __shfl_down_sync(0xffffffff, lx, s), oly = __shfl_down_sync(0xffffffff, ly, s);
                if (lane + s < 32) { two_sum(hx, lx, ohx); lx += olx; two_sum(hy, ly, ohy); ly += oly; }
            } else if (lane + s < 32) { hx += ohx; hy += ohy; }
        }
        if (!lane) part[piece * M * M + (j + c) * M + i + r] = {hx + lx, hy + ly};
    }
}
__global__ void finish(Z *o, const Z *sum, int B) {
    int i = threadIdx.x; if (i >= M * M) return;
    double sx = 0, cx = 0, sy = 0, cy = 0; bool fx = true, fy = true;
    for (int b = 0; b < B; b++) { Z u = sum[b * M * M + i]; fx &= isfinite(u.x); fy &= isfinite(u.y);
        double tx = sx + u.x; cx += fabs(sx) >= fabs(u.x) ? (sx - tx) + u.x : (u.x - tx) + sx; sx = tx;
        double ty = sy + u.y; cy += fabs(sy) >= fabs(u.y) ? (sy - ty) + u.y : (u.y - ty) + sy; sy = ty; }
    double rx = sx + cx, ry = sy + cy;
    if ((!isfinite(rx) && fx) || (!isfinite(ry) && fy)) { // overflow-safe rescaled reduction
        const double sc = 1.0 / 1024.0; sx = cx = sy = cy = 0;
        for (int b = 0; b < B; b++) { Z u = sum[b * M * M + i];
            double vx = u.x * sc, tx = sx + vx; cx += fabs(sx) >= fabs(vx) ? (sx - tx) + vx : (vx - tx) + sx; sx = tx;
            double vy = u.y * sc, ty = sy + vy; cy += fabs(sy) >= fabs(vy) ? (sy - ty) + vy : (vy - ty) + sy; sy = ty; }
        if (!isfinite(rx) && fx) rx = (sx + cx) * 1024.0;
        if (!isfinite(ry) && fy) ry = (sy + cy) * 1024.0;
    }
    o[i] = {-rx, -ry};
}
static bool host_imbal(const double *x, size_t n, double &peak) { // n complex numbers; the caller need not align to 16
    double mr = 0, mi = 0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs(x[2 * i]), b = fabs(x[2 * i + 1]);
        if (a > 0 && b > 0 && (a > 1e9 * b || b > 1e9 * a)) { peak = fmax(peak, fmax(a, b)); return true; }
        if (a > mr) mr = a; if (b > mi) mi = b;
    }
    peak = fmax(peak, fmax(mr, mi));
    return mr > 0 && mi > 0 && (mr > 1e6 * mi || mi > 1e6 * mr);
}
struct GpuCtx {
    cublasHandle_t h = nullptr; cudaStream_t st = nullptr; int cap_n = 0, device = 0; // device: of h, st and the workspace
    Z *x = nullptr, *a = nullptr, *bank = nullptr, *part = nullptr, *out = nullptr;
    double *d = nullptr, *pa = nullptr, *px = nullptr, *pr = nullptr;
    int release() {
        int rc = 0; cap_n = 0;
        if (st) { cudaError_t e = cudaStreamSynchronize(st); if (e != cudaSuccess && !rc) rc = (int)e; }
        auto fre = [&](auto *&p) { if (p) { cudaError_t e = cudaFree(p); if (e == cudaSuccess) p = nullptr; else if (!rc) rc = (int)e; } };
        fre(x); fre(d); fre(a); fre(bank); fre(out); fre(part); fre(pa); fre(px); fre(pr);
        return rc;
    }
    int ensure(int N) {
        if (!h) { OK(cudaGetDevice(&device)); OK(cublasCreate(&h)); OK(cudaStreamCreate(&st)); OK(cublasSetStream(h, st)); }
        if (N <= cap_n) return 0;
        OK(cudaError_t(release()));
        int H = N / 2, S = 14 * H; size_t L = (size_t)N * N, AL = (size_t)S * H, P = 14 * L;
        OK(dalloc(x, 2 * L)); OK(dalloc(d, 14 * (size_t)N)); OK(dalloc(a, 2 * AL)); OK(dalloc(bank, 2 * M * L));
        OK(dalloc(out, M * M)); OK(dalloc(part, 256 * M * M)); OK(dalloc(pa, 6 * AL)); OK(dalloc(px, 6 * L)); OK(dalloc(pr, 6 * P)); cap_n = N;
        return 0;
    }
    int destroy() {
        int rc = release();
        if (st) { cudaError_t e = cudaStreamDestroy(st); if (e == cudaSuccess) st = nullptr; else if (!rc) rc = (int)e; }
        if (h) { cublasStatus_t s = cublasDestroy(h); if (s == CUBLAS_STATUS_SUCCESS) h = nullptr; else if (!rc) rc = (int)s; }
        return rc;
    }
    // No destructor: the only instance is static, and at process exit the CUDA runtime and cuBLAS may be gone already.
    // meson_gpu_release frees the cache while they are alive.
};
static std::mutex g_meson_mu;
static GpuCtx g_meson_ctx;
extern "C" int meson_gpu_release(void) {
    std::lock_guard<std::mutex> lk(g_meson_mu);
    return g_meson_ctx.destroy();
}
static int meson_locked(GpuCtx &g, int N, const double *f, const double *r, const double *const *ds, const double *const *hs, Z *out) {
    if (int rc = g.ensure(N)) return rc;
    (void)cudaGetLastError(); // the checks after the launches must see this call's errors only
    int H = N / 2, S = 14 * H; size_t L = (size_t)N * N, AL = (size_t)S * H, P = 14 * L;
    int B = (int)((L + 4095) / 4096); B = B < 1 ? 1 : (B > 256 ? 256 : B); size_t K = (L + B - 1) / B;
    double pf = 0, pr_ = 0, ph = 0;
    bool use4m = host_imbal(f, L, pf) | host_imbal(r, L, pr_);
    for (int j = 0; j < 28; j++) use4m |= host_imbal(hs[j], (size_t)H * H, ph);
    double pd = 0; // the diagonals are real and scale f and r like the blocks hs
    for (int j = 0; j < 14; j++) for (int i = 0; i < N; i++) pd = fmax(pd, fabs(ds[j][i]));
    double side = fmax(ph, pd), bound = pf * pr_ * (side > 1.0 ? side * side : 1.0);
    OK(cudaMemcpyAsync(g.x, f, L * sizeof(Z), cudaMemcpyHostToDevice, g.st));
    OK(cudaMemcpyAsync(g.x + L, r, L * sizeof(Z), cudaMemcpyHostToDevice, g.st));
    for (int j = 0; j < 14; j++) OK(cudaMemcpyAsync(g.d + (size_t)j * N, ds[j], N * sizeof(double), cudaMemcpyHostToDevice, g.st));
    for (int j = 0; j < 28; j++) OK(cudaMemcpyAsync(g.a + (size_t)j * H * H, hs[j], (size_t)H * H * sizeof(Z), cudaMemcpyHostToDevice, g.st));
    dim3 jg((N + 31) / 32, (N + 31) / 32, 2 * M), jb(32, 8);
    if (!use4m) {
        const double u = 1.0, v = 0.0;
        planes<<<(2 * AL + 255) / 256, 256, 0, g.st>>>(g.a, g.pa, AL, H, S, true);
        planes<<<(2 * L + 255) / 256, 256, 0, g.st>>>(g.x, g.px, L, H, S, false);
        OK(cudaGetLastError());
        OK(cublasDgemmStridedBatched(g.h, CUBLAS_OP_N, CUBLAS_OP_N, S, 2 * N, H, &u, g.pa, S, AL, g.px, H, L, &v, g.pr, S, P, 6));
        join<true><<<jg, jb, 0, g.st>>>(g.x, g.d, nullptr, g.pr, g.bank, N, H, S, L, P);
    } else {
        const Z one = {1.0, 0.0}, zero = {0.0, 0.0};
        Z *wide = reinterpret_cast<Z*>(g.pa), *raw = reinterpret_cast<Z*>(g.pr);
        reorder<<<(2 * AL + 255) / 256, 256, 0, g.st>>>(g.a, wide, AL, H, S);
        OK(cudaGetLastError());
        for (int b = 0; b < 2; b++) OK(cublasZgemm(g.h, CUBLAS_OP_N, CUBLAS_OP_N, S, 2 * N, H, &one, wide + b * AL, S, g.x + b * L, H, &zero, raw + b * P, S));
        join<false><<<jg, jb, 0, g.st>>>(g.x, g.d, raw, nullptr, g.bank, N, H, S, L, P);
    }
    if (use4m) cells<true><<<(B * 49 + 3) / 4, 128, 0, g.st>>>(g.bank, g.part, L, B, K);
    else cells<false><<<(B * 49 + 3) / 4, 128, 0, g.st>>>(g.bank, g.part, L, B, K);
    finish<<<1, 448, 0, g.st>>>(g.out, g.part, B);
    OK(cudaGetLastError()); // join, cells and finish
    OK(cudaMemcpyAsync(out, g.out, M * M * sizeof(Z), cudaMemcpyDeviceToHost, g.st));
    OK(cudaStreamSynchronize(g.st));
    if (!use4m && bound > 0.0) { // detect intra-warp cancellation (e.g. 2^60 + 1 - 2^60) and replay with TwoSum
        bool retry = false;
        for (int i = 0; i < M * M; i++) if ((isfinite(out[i].x) && fabs(out[i].x) <= 1e-11 * bound) || (isfinite(out[i].y) && fabs(out[i].y) <= 1e-11 * bound)) { retry = true; break; }
        if (retry) {
            cells<true><<<(B * 49 + 3) / 4, 128, 0, g.st>>>(g.bank, g.part, L, B, K);
            finish<<<1, 448, 0, g.st>>>(g.out, g.part, B);
            OK(cudaGetLastError());
            OK(cudaMemcpyAsync(out, g.out, M * M * sizeof(Z), cudaMemcpyDeviceToHost, g.st));
            OK(cudaStreamSynchronize(g.st));
        }
    }
    return 0;
}
extern "C" int bismuth_gpu_meson(int N, const double *f, const double *r, const double *const *ds, const double *const *hs, double *out) {
    if (N < 2 || N > 65536 || (N & 1) != 0 || !f || !r || !ds || !hs || !out) return BISMUTH_GPU_BAD_ARGUMENT; // the bound keeps the sizes from overflowing
    for (int j = 0; j < 28; j++) if (!hs[j] || (j < 14 && !ds[j])) return BISMUTH_GPU_BAD_ARGUMENT;
    std::lock_guard<std::mutex> lk(g_meson_mu);
    int now;
    if (cudaGetDevice(&now) != cudaSuccess) return BISMUTH_GPU_CUDA_ERROR;
    if (g_meson_ctx.h && now != g_meson_ctx.device) return BISMUTH_GPU_WRONG_DEVICE; // the cache stays; meson_gpu_release frees it
    Z table[M * M];
    int rc = meson_locked(g_meson_ctx, N, f, r, ds, hs, table);
    if (rc) g_meson_ctx.destroy(); // waits for the stream, then frees the workspace
    else memcpy(out, table, sizeof table);
    return rc;
}
