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

int main(void) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) { puts("no CUDA device"); return 1; }
    meson(devices);
    puts(failures ? "GPU smoke test FAILED" : "GPU smoke test passed");
    return failures != 0;
}
