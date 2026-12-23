/* On-request smoke test of the CUDA libraries. scripts/build_gpu.sh compiles it; with --run it uses the GPU. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime_api.h>
#include "bismuth_gpu.h"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

/* The meson call reports errors instead of aborting and leaves out alone then. N = 4. */
static void meson(int devices) {
    static double f[32], r[32], d[4], h[8], out[882];
    const double *ds[14], *hs[28];
    for (int i = 0; i < 32; ++i) { f[i] = sin(i + 1.0); r[i] = cos(i + 1.0); }
    for (int i = 0; i < 8; ++i) { h[i] = 0.25 * (i + 1); if (i < 4) d[i] = 1.0 + i; }
    for (int j = 0; j < 28; ++j) { hs[j] = h; if (j < 14) ds[j] = d; }
    out[0] = 7.0;
    CHECK(bismuth_gpu_meson(601, f, r, ds, hs, out) == BISMUTH_GPU_BAD_ARGUMENT);
    CHECK(bismuth_gpu_meson(4, NULL, r, ds, hs, out) == BISMUTH_GPU_BAD_ARGUMENT);
    /* 7 TB of device memory: fails before any input is read, and the process goes on */
    CHECK(bismuth_gpu_meson(65536, f, r, ds, hs, out) == BISMUTH_GPU_NO_MEMORY && out[0] == 7.0);
    CHECK(bismuth_gpu_meson(4, f, r, ds, hs, out) == BISMUTH_GPU_OK && isfinite(out[0]) && out[0] != 7.0);
    if (devices > 1) {
        CHECK(cudaSetDevice(1) == cudaSuccess);
        CHECK(bismuth_gpu_meson(4, f, r, ds, hs, out) == BISMUTH_GPU_WRONG_DEVICE);
        CHECK(cudaSetDevice(0) == cudaSuccess);
    } else puts("one device: the wrong-device check of the meson call is skipped");
    CHECK(meson_gpu_release() == 0);
}

/* Free Wilson operator on 4^4: unit links, clover 4.5, periodic. Sites even first, s = lexicographic index / 2. */
static void dirac(int devices) {
    static float l32[256 * 48]; static double l64[256 * 48], b[2 * 3072], bad[2 * 3072], x[2 * 3072], y[2 * 3072], t[3072];
    static struct Clover32 c32[256], i32[256]; static struct Clover64 c64[256], i64[256];
    static int fwd[1024], bwd[1024]; static uint8_t wrap[256];
    for (int i = 0; i < 256; ++i) {
        int id = (((i >> 6) + (i >> 4) + (i >> 2) + i) & 1) * 128 + i / 2, stride[4] = {64, 1, 4, 16};
        for (int mu = 0; mu < 4; ++mu) {
            int k = i / stride[mu] % 4;
            fwd[id * 4 + mu] = (i + ((k + 1) % 4 - k) * stride[mu]) / 2; bwd[id * 4 + mu] = (i + ((k + 3) % 4 - k) * stride[mu]) / 2;
            l32[(id * 4 + mu) * 12] = l32[(id * 4 + mu) * 12 + 8] = 1.0f; l64[(id * 4 + mu) * 12] = l64[(id * 4 + mu) * 12 + 8] = 1.0;
        }
        for (int h = 0; h < 12; ++h) { (&c32[i].d[0][0])[h] = 4.5f; (&i32[i].d[0][0])[h] = 1 / 4.5f; (&c64[i].d[0][0])[h] = 4.5; (&i64[i].d[0][0])[h] = 1 / 4.5; }
    }
    for (int i = 0; i < 2 * 3072; ++i) { b[i] = sin(i + 1.0); bad[i] = i == 5 ? NAN : b[i]; }
    CHECK(dirac_gpu_alloc_pinned((size_t)1 << 62) == NULL); /* leaves an old CUDA error that must not fail the next call */
    struct DiracGpuCtx *ctx = dirac_gpu_create(4, 4, 4, 4, l32, c32, i32, l64, c64, i64, fwd, bwd, wrap);
    CHECK(ctx != NULL);
    if (!ctx) return;
    double res = 1.0, diff = 0.0, norm = 0.0;
    CHECK(dirac_gpu_solve_full_f64(ctx, 1, 0, 1e-10, 500, b, b + 3072, x, x + 3072, &res, NULL, NULL, NULL) == 0 && res <= 1e-10);
    /* A right-hand side of 1e-158: norm^2 stays nonzero, the residual's squares do not. */
    for (int i = 0; i < 3072; ++i) t[i] = b[i] * 1e-158;
    CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-10, 500, b, x, NULL, NULL, NULL) == 0);
    CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-10, 500, t, y, NULL, NULL, NULL) == 0);
    for (int i = 0; i < 3072; ++i) { diff += pow(y[i] * 1e158 - x[i], 2); norm += x[i] * x[i]; }
    CHECK(norm > 0 && sqrt(diff / norm) < 1e-8);
    /* Stream: a good batch, then one with a NaN. The second gets zeros, not the first one's solution. */
    const double *in[2] = {b, bad}; double *out[2] = {x, y}, sum = 0.0;
    CHECK(dirac_gpu_solve_stream_f64(ctx, 2, 1, 0, 1e-10, 500, in, out, &res, NULL) == BISMUTH_GPU_NOT_FINITE && isnan(res));
    for (int i = 0; i < 2 * 3072; ++i) sum += fabs(y[i]);
    CHECK(sum == 0.0 && x[0] != 0.0);
    CHECK(dirac_gpu_solve_full_f64(ctx, 33, 0, 1e-10, 500, b, b + 3072, x, x + 3072, &res, NULL, NULL, NULL) == BISMUTH_GPU_BAD_ARGUMENT);
    if (devices > 1) {
        CHECK(cudaSetDevice(1) == cudaSuccess);
        CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-10, 500, b, x, NULL, NULL, NULL) == BISMUTH_GPU_WRONG_DEVICE);
        CHECK(cudaSetDevice(0) == cudaSuccess);
    }
    dirac_gpu_destroy(ctx);
    /* No hopping (twrap 4) and clover 0.5, so x = 2 b. An answer that overflows is not a solution. */
    for (int i = 0; i < 256; ++i) { wrap[i] = 4; for (int h = 0; h < 12; ++h) { (&c32[i].d[0][0])[h] = 0.5f; (&i32[i].d[0][0])[h] = 2; (&c64[i].d[0][0])[h] = 0.5; (&i64[i].d[0][0])[h] = 2; } }
    ctx = dirac_gpu_create(4, 4, 4, 4, l32, c32, i32, l64, c64, i64, fwd, bwd, wrap);
    CHECK(ctx != NULL);
    if (!ctx) return;
    static double zero[3072], one[3072], xe[3072], xo[3072];
    one[0] = 0x1p1023;
    CHECK(dirac_gpu_solve_full_f64(ctx, 1, 0, 1e-10, 500, zero, one, xe, xo, &res, NULL, NULL, NULL) == BISMUTH_GPU_NOT_FINITE && isnan(res));
    CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-10, 500, one, xe, NULL, NULL, NULL) == BISMUTH_GPU_NOT_FINITE);
    /* 2^1024 is not a number, the solution 2^-1023 of a right-hand side 2^-1024 is one. */
    one[0] = 0x1p-1024;
    CHECK(dirac_gpu_solve_full_f64(ctx, 1, 0, 1e-10, 500, zero, one, xe, xo, &res, NULL, NULL, NULL) == 0 && xo[0] == 0x1p-1023);
    CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-10, 500, one, xe, NULL, NULL, NULL) == 0 && xe[0] == 0x1p-1023);
    dirac_gpu_destroy(ctx);
    /* Clover 2, so x = b / 2. Half of the smallest number rounds to 0, which solves nothing. */
    for (int i = 0; i < 256; ++i) for (int h = 0; h < 12; ++h) { (&c32[i].d[0][0])[h] = 2; (&i32[i].d[0][0])[h] = 0.5f; (&c64[i].d[0][0])[h] = 2; (&i64[i].d[0][0])[h] = 0.5; }
    ctx = dirac_gpu_create(4, 4, 4, 4, l32, c32, i32, l64, c64, i64, fwd, bwd, wrap);
    CHECK(ctx != NULL);
    if (!ctx) return;
    for (int steps = 1; steps < 3; ++steps) {
        one[0] = steps * 0x1p-1074;
        CHECK(dirac_gpu_solve_full_f64(ctx, 1, 0, 1e-10, 500, zero, one, xe, xo, &res, NULL, NULL, NULL) == 2 - steps && xo[0] == (steps - 1) * 0x1p-1074 && res == 2 - steps);
        CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-10, 500, one, xe, NULL, NULL, NULL) == 2 - steps && xe[0] == (steps - 1) * 0x1p-1074);
    }
    /* An error of 1e-200 next to a solution of order one: its square is no number, but it is not zero, and it has a size. */
    for (int k = 0; k < 2; ++k) {
        one[0] = 1.0 + 0.5 * k; one[24] = 1e-200;
        CHECK(dirac_gpu_solve_full_f64(ctx, 1, 0, 1e-180, 500, one, zero, xe, xo, &res, NULL, NULL, NULL) == 0 && fabs(res * one[0] / 1e-200 - 1.0) < 1e-12 && xe[0] == one[0] / 2 && xe[24] == 0.0);
        CHECK(dirac_gpu_solve_full_f64(ctx, 1, 0, 1e-320, 500, one, zero, xe, xo, &res, NULL, NULL, NULL) == 0 && res < 1e-215 && fabs(xe[24] / 0.5e-200 - 1.0) < 1e-12);
        CHECK(dirac_gpu_solve_schur_f64(ctx, 1, 0, 1e-320, 500, one, xe, NULL, NULL, NULL) == 0 && fabs(xe[24] / 0.5e-200 - 1.0) < 1e-12);
    }
    dirac_gpu_destroy(ctx);
}

int main(void) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) { puts("no CUDA device"); return 1; }
    meson(devices);
    dirac(devices);
    puts(failures ? "GPU smoke test FAILED" : "GPU smoke test passed");
    return failures != 0;
}
