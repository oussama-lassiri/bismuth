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
#include "duet2.cuh"
#include "solve2.cuh"
#include "lean.cuh"
#include "solve3.cuh"

static void mark(int group, cudaStream_t stream) {
#ifdef PROFILE
    if (group < 0)
        trace.end(stream);
    else
        trace.begin(group, stream);
#endif
}
extern "C" void profiler(bool start) {
#ifdef PROFILE
    if (start)
        trace.init();
    else
        trace.release();
#endif
}

// [16][2 * half] <-> [parity][half][16]. Tile covers 32 doubles in each lane.
// Both directions use aligned contiguous global reads and writes.
template <bool pack>
__global__ void rearrange(double *canonical, double *even, double *odd, int half) {
    __shared__ double tile[16][33];
    int base = blockIdx.x * 32;
    int x = threadIdx.x, y = threadIdx.y;
    double *native = blockIdx.y ? odd : even;
    int index = blockIdx.y * half + base;
    for (int j = y; j < 16; j += 8) {
        if (pack)
            tile[j][x] = canonical[j * (2 * half) + index + x];
        else
            tile[x % 16][2 * j + x / 16] = native[(base + 2 * j) * 16 + x];
    }
    __syncthreads();
    for (int j = y; j < 16; j += 8) {
        if (pack)
            native[(base + 2 * j) * 16 + x] = tile[x % 16][2 * j + x / 16];
        else
            canonical[j * (2 * half) + index + x] = tile[j][x];
    }
}

extern "C" void workspace(DiracGpuCtx *ctx, double **buffers) {
    std::lock_guard<std::mutex> guard(ctx->mtx);
    gpu_ok(ensure_full_ws_locked(ctx, 16, true, false));
    int chunks = getenv("DUET_CHUNKS") ? atoi(getenv("DUET_CHUNKS")) : 2;
    if (chunks < 1 || chunks > ctx->lz) abort();
    tables2_build(ctx, chunks);
    printf("BLOCKS %d\n", chunks);
    buffers[0] = ctx->ws_be64;
    buffers[1] = ctx->ws_bo64;
    buffers[2] = ctx->ws_xe64;
    buffers[3] = ctx->ws_xo64;
}

// Dispatch tags: 6 Charm, 12 Light, 10 Em1; 8 is the Poly8 control.
static Policy2 policy2(int tag) {
    Policy2 p = tag == 6 ? Policy2{1.9, 6, 1, 0} : tag == 12 ? Policy2{2.625, 40, .14, 2} : Policy2{2.3, 20, .32, 0};
#ifdef DUET_PILOT
    if (getenv("DUET_A")) p.a = atof(getenv("DUET_A"));
    if (getenv("DUET_CAP")) p.cap = atoi(getenv("DUET_CAP"));
    if (getenv("DUET_RATE")) p.rate = atof(getenv("DUET_RATE"));
    if (getenv("DUET_MARGIN")) p.margin = atof(getenv("DUET_MARGIN"));
#endif
    return p;
}

extern "C" int batch(DiracGpuCtx *ctx, int degree, const double *input, double *output,
                     double *worst, int *mv, int *rst, double *inner, double *stages, int *changes,
                     bool folded) {
#ifdef LEARNED
    if (folded || (degree!=6 && degree!=12)) return -1;
#endif
    if (folded && (!input || degree != 8))
        return -1;
    if (degree != 6 && degree != 8 && degree != 10 && degree != 12)
        return -1;
    std::lock_guard<std::mutex> guard(ctx->mtx);
    int h = ctx->half_vol * 24;
    if (h % 32 || ctx->ws_R != 16 || !ctx->ws_fp16 || bool(input) != bool(output))
        return -1;
    // The 8-float-per-element solver pool is idle before and after the solve.
    // Two doubles per element fit; all accesses are ordered on the context stream.
    auto scratch = reinterpret_cast<double *>(ctx->ws_pool);
    auto st = ctx->stream;
    dim3 grid(h / 32, 2), block(32, 8);
    size_t bytes = size_t(h) * 32 * sizeof(double);
    if (input) {
        mark(5, st);
        gpu_ok(cudaMemcpyAsync(scratch, input, bytes, cudaMemcpyHostToDevice, st));
        mark(-1, st);
        mark(6, st);
        if (!folded)
            rearrange<true><<<grid, block, 0, st>>>(scratch, ctx->ws_be64, ctx->ws_bo64, h);
        mark(-1, st);
        gpu_ok(cudaGetLastError());
    }
    fold = folded;
    folded_output = nullptr;
    poly_length = degree;
    mode_changes = 0;
    int rc = -3;
    if (degree != 8) {
        Policy2 p = policy2(degree);
        mark(0, st);
        // The lean step is rougher, so Em1 corrections are shorter: 16 pairs at an expected 0.29 per pair.
        Policy2 lean = degree == 10 ? Policy2{2.3, 16, .29, 0} : p;
#ifdef DUET_PILOT
        if (getenv("DUET_A")) lean.a = atof(getenv("DUET_A"));
        if (getenv("DUET3_CAP")) lean.cap = atoi(getenv("DUET3_CAP"));
        if (getenv("DUET_RATE")) lean.rate = atof(getenv("DUET_RATE"));
#endif
        rc = solve3(ctx, lean, 1e-10, 1500, worst, mv, rst, inner);
        if (rc) { ++mode_changes; rc = solve2(ctx, policy2(degree), 1e-10, 1500, worst, mv, rst, inner); }
        mark(-1, st);
        if (rc) { ++mode_changes; poly_length = 8; }
    }
    if (rc) rc = solve_full_dev_locked(ctx, 16, 4, 1e-10, 1500, worst, mv, rst, inner);
#ifdef LEARNED
#include "entry.inc"
#endif
    fold = false;
    *changes = mode_changes + (folded && !folded_output);
    poly_length = 8;
    if (!rc && output) {
        mark(7, st);
        if (folded_output)
            scratch = folded_output;
        else
            rearrange<false><<<grid, block, 0, st>>>(scratch, ctx->ws_xe64, ctx->ws_xo64, h);
        mark(-1, st);
        gpu_ok(cudaGetLastError());
        mark(8, st);
        gpu_ok(cudaMemcpyAsync(output, scratch, bytes, cudaMemcpyDeviceToHost, st));
        mark(-1, st);
    }
    gpu_ok(cudaStreamSynchronize(st));
#ifdef PROFILE
    trace.read(stages);
#endif
    return rc;
}
#include "layout.cuh"
#ifdef LEARNED
extern "C" void replay_boundary(DiracGpuCtx* ctx,bool reset) {
    std::lock_guard<std::mutex> guard(ctx->mtx);
    auto& p=ctx->plan;
    if(reset) {p=Replay{};return;}
    printf("LEARNED lane=%d weights=%zu train_ms=%.9g residual=%.12g tiles=%d shifts=%d retries=%d\n",
           p.lane,p.weights.size(),p.train_ms,p.residual,p.tiles,p.shifts,p.retries);
}
#endif
