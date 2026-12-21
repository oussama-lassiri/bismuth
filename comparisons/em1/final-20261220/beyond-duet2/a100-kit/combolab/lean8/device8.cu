#include <cuda_runtime.h>
#include "fold.cuh"
#include <cstdio>
#include <cstdlib>

static void gpu_ok(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "GPU269: %s\n", cudaGetErrorString(status));
        abort();
    }
}

static thread_local int poly_length = 8, mode_changes = 0;
#ifdef PROFILE
#include "trace.cuh"
#include "profile.inc"
#else
#include "clean.inc"
#endif
// Combined engine: Comet's solver (comet/solve2.cuh and comet/duet2.cuh, unchanged) with the lean 8-bit
// half-step of lean8.cuh in place of hop2. Everything else in this file is comet/device2.cu.
#include "duet2.cuh"
#include "lean8.cuh"
#define hop2 hop8
#include "solve2.cuh"
#undef hop2

extern "C" void profiler(bool start) {
#ifdef PROFILE
    if (start)
        trace.init();
    else
        trace.release();
#endif
}

extern "C" void workspace(DiracGpuCtx *ctx, double **buffers) {
    std::lock_guard<std::mutex> guard(ctx->mtx);
    gpu_ok(ensure_full_ws_locked(ctx, 16, true, false));
    int chunks = getenv("DUET_CHUNKS") ? atoi(getenv("DUET_CHUNKS")) : 2;
    if (chunks < 1 || chunks > ctx->lz)
        abort();
    tables2_build(ctx, chunks);
    // Resident-only: no host staging area, baseline Krylov fallback or solver scratch.
    gpu_ok(cudaFree(ctx->ws_pool));
    ctx->ws_pool = nullptr;
    gpu_ok(cudaFree(ctx->ws_r64));
    ctx->ws_r64 = nullptr;
    gpu_ok(cudaFree(ctx->d_links12_h));
    ctx->d_links12_h = nullptr;
    gpu_ok(cudaFree(ctx->d_cl_inv_h));
    ctx->d_cl_inv_h = nullptr;
    gpu_ok(cudaMalloc(&ctx->ws_pool, size_t(ctx->half_vol) * 384 * sizeof(float)));
    printf("BLOCKS %d\n", chunks);
    buffers[0] = ctx->ws_be64;
    buffers[1] = ctx->ws_bo64;
    buffers[2] = ctx->ws_xe64;
    buffers[3] = ctx->ws_xo64;
}

// Dispatch tags: 6 Charm, 12 Light, 10 Em1.
static Policy2 policy2(int tag) {
    Policy2 p = tag == 6    ? Policy2{1.9, 4, 1, 0}
                : tag == 12 ? Policy2{2.625, 24, .14, 2}
                            : Policy2{2.3, 13, .32, 0};
#ifdef DUET_PILOT
    if (getenv("DUET_A"))
        p.a = atof(getenv("DUET_A"));
    if (getenv("DUET_CAP"))
        p.cap = atoi(getenv("DUET_CAP"));
    if (getenv("DUET_RATE"))
        p.rate = atof(getenv("DUET_RATE"));
    if (getenv("DUET_MARGIN"))
        p.margin = atof(getenv("DUET_MARGIN"));
#endif
    return p;
}

extern "C" int batch(DiracGpuCtx *ctx, int degree, const double *input, double *output, double *worst,
                     int *mv, int *rst, double *inner, double *stages, int *changes, bool folded) {
    if (input || output || folded || (degree != 6 && degree != 12 && degree != 10))
        return -1;
    std::lock_guard<std::mutex> guard(ctx->mtx);
    *changes = 0;
    int rc = solve2(ctx, policy2(degree), 1e-10, 1500, worst, mv, rst, inner);
    gpu_ok(cudaStreamSynchronize(ctx->stream));
    return rc;
}

// Audit-only transpose. The parity RHS scratch is dead after the solve.
__global__ void export_parity(const double *x, double *to, int h) {
    __shared__ double tile[16][33];
    int i = blockIdx.x * 32, a = threadIdx.x, b = threadIdx.y;
    for (int j = b; j < 16; j += 8)
        tile[a % 16][2 * j + a / 16] = x[(i + 2 * j) * 16 + a];
    __syncthreads();
    for (int j = b; j < 16; j += 8)
        to[j * h + i + a] = tile[j][a];
}
extern "C" void read_solution(DiracGpuCtx *ctx, double *out) {
    std::lock_guard<std::mutex> guard(ctx->mtx);
    int h = ctx->half_vol * 24;
    if (h % 32)
        abort();
    for (int par = 0; par < 2; par++) {
        export_parity<<<h / 32, dim3(32, 8), 0, ctx->stream>>>(par ? ctx->ws_xo64 : ctx->ws_xe64,
                                                               ctx->ws_bt64, h);
        gpu_ok(cudaGetLastError());
        gpu_ok(cudaMemcpy2DAsync(out + par * h, 2 * h * sizeof(double), ctx->ws_bt64, h * sizeof(double),
                                 h * sizeof(double), 16, cudaMemcpyDeviceToHost, ctx->stream));
    }
    gpu_ok(cudaStreamSynchronize(ctx->stream));
}
