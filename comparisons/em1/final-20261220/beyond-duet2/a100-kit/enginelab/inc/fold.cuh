// Merge the original per-lane magnitude check with the canonical -> native copy.
// Only 16 lanes, both half volumes divisible by 32. Each warp has two lanes.
__global__ void pack_max(const double *input, double *even, double *odd, int h, double *maximum) {
    __shared__ double tile[16][33];
    int x = threadIdx.x, y = threadIdx.y;
    unsigned long long m[2] = {};
    auto dst = blockIdx.y ? odd : even;
    for (int base = blockIdx.x * 32; base < h; base += gridDim.x * 32) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            double v = input[(y + j * 8) * (2 * h) + blockIdx.y * h + base + x];
            tile[y + j * 8][x] = v;
            unsigned long long bits =
                isnan(v) ? 0x7ff8000000000000ULL : __double_as_longlong(fabs(v));
            m[j] = max(m[j], bits);
        }
        __syncthreads();
        for (int j = y; j < 16; j += 8)
            dst[(base + 2 * j) * 16 + x] = tile[x % 16][2 * j + x / 16];
        __syncthreads();
    }
    for (int j = 0; j < 2; j++) {
        for (int k = 16; k; k >>= 1)
            m[j] = max(m[j], __shfl_down_sync(0xffffffff, m[j], k));
        if (!x)
            atomicMax(reinterpret_cast<unsigned long long *>(maximum) + y + j * 8, m[j]);
    }
}
static thread_local bool fold = false;
static thread_local double *folded_output = nullptr;
