// Bismuth RTX 5080 (Blackwell sm_120) Multi-RHS 4D Wilson-Clover CUDA Engine.
// Fused register-resident A_oo^{-1} D_oe and A_ee - D_eo in FP32 and per-site scaled-FP16,
// plus fair SoA-site R=1 baseline. Exact openQCD 2.4.3 chiral basis & anti-periodic time BC.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct Clover32 {
    float d[2][6];
    float u[2][15][2];
};

struct DiracGpuCtx {
    int lt, lx, ly, lz, vol, half_vol;
    float *d_links12;    // [vol * 4 * 12]
    __half *d_links12_h; // [vol * 4 * 12]
    Clover32 *d_cl;      // [vol]
    Clover32 *d_cl_inv;  // [vol]
    int *d_fwd;          // [vol * 4]
    int *d_bwd;          // [vol * 4]
    uint8_t *d_twrap;    // [vol]
    cudaStream_t stream;
};

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    return nullptr; } } while(0)

#define CK_INT(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    return -1; } } while(0)

__global__ void f32_to_f16_arr(const float *__restrict__ in, __half *__restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__device__ __forceinline__ void unpack12_load(const float *__restrict__ p, bool dag, float s, float u[18]) {
    float a[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) a[i] = __ldg(p + i);
    auto cm = [](float ar, float ai, float br, float bi, float cr, float ci, float dr, float di, float &or_, float &oi) {
        or_ = (ar*br - ai*bi) - (cr*dr - ci*di);
        oi  = -((ar*bi + ai*br) - (cr*di + ci*dr));
    };
    float c0r, c0i, c1r, c1i, c2r, c2i;
    cm(a[2],a[3], a[10],a[11], a[4],a[5], a[8],a[9], c0r, c0i);
    cm(a[4],a[5], a[6],a[7],   a[0],a[1], a[10],a[11], c1r, c1i);
    cm(a[0],a[1], a[8],a[9],   a[2],a[3], a[6],a[7], c2r, c2i);
    float raw[18] = {a[0],a[1],a[2],a[3],a[4],a[5], a[6],a[7],a[8],a[9],a[10],a[11], c0r,c0i,c1r,c1i,c2r,c2i};
    if (!dag) {
        #pragma unroll
        for (int i = 0; i < 18; ++i) u[i] = raw[i] * s;
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                u[r*6 + c*2]     =  raw[c*6 + r*2] * s;
                u[r*6 + c*2 + 1] = -raw[c*6 + r*2 + 1] * s;
            }
        }
    }
}

__device__ __forceinline__ void unpack12_load_h(const __half *__restrict__ p, bool dag, float s, float u[18]) {
    float a[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) a[i] = __half2float(__ldg(p + i));
    auto cm = [](float ar, float ai, float br, float bi, float cr, float ci, float dr, float di, float &or_, float &oi) {
        or_ = (ar*br - ai*bi) - (cr*dr - ci*di);
        oi  = -((ar*bi + ai*br) - (cr*di + ci*dr));
    };
    float c0r, c0i, c1r, c1i, c2r, c2i;
    cm(a[2],a[3], a[10],a[11], a[4],a[5], a[8],a[9], c0r, c0i);
    cm(a[4],a[5], a[6],a[7],   a[0],a[1], a[10],a[11], c1r, c1i);
    cm(a[0],a[1], a[8],a[9],   a[2],a[3], a[6],a[7], c2r, c2i);
    float raw[18] = {a[0],a[1],a[2],a[3],a[4],a[5], a[6],a[7],a[8],a[9],a[10],a[11], c0r,c0i,c1r,c1i,c2r,c2i};
    if (!dag) {
        #pragma unroll
        for (int i = 0; i < 18; ++i) u[i] = raw[i] * s;
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                u[r*6 + c*2]     =  raw[c*6 + r*2] * s;
                u[r*6 + c*2 + 1] = -raw[c*6 + r*2 + 1] * s;
            }
        }
    }
}

__device__ __forceinline__ void apply_hop_reg(
    const float src[24], float acc[24], const float u[18], int mu, bool plus
) {
    // openQCD chiral spin projection & reconstruction (0 multiplies)
    static const int Q0[4] = {2, 3, 3, 2};
    static const int Q1[4] = {3, 2, 2, 3};
    static const int PM[4][2][2] = {
        {{0,0},{1,1}}, {{2,2},{3,3}}, {{0,1},{1,0}}, {{2,3},{3,2}}
    };
    static const int RM[4][2][2] = {
        {{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}}
    };
    int pl = plus ? 1 : 0;
    #pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        int qsp = (hs == 0) ? Q0[mu] : Q1[mu];
        int pm = PM[mu][pl][hs];
        int rm = RM[mu][pl][hs];
        float hr[3], hi[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float pr = src[(hs*3 + c)*2], pi = src[(hs*3 + c)*2 + 1];
            float qr = src[(qsp*3 + c)*2], qi = src[(qsp*3 + c)*2 + 1];
            if      (pm == 0) { hr[c] = pr + qr; hi[c] = pi + qi; }
            else if (pm == 1) { hr[c] = pr - qr; hi[c] = pi - qi; }
            else if (pm == 2) { hr[c] = pr - qi; hi[c] = pi + qr; }
            else              { hr[c] = pr + qi; hi[c] = pi - qr; }
        }
        #pragma unroll
        for (int ci = 0; ci < 3; ++ci) {
            int b = ci * 6;
            float ar = fmaf(u[b], hr[0], fmaf(-u[b+1], hi[0], fmaf(u[b+2], hr[1], fmaf(-u[b+3], hi[1], fmaf(u[b+4], hr[2], -u[b+5]*hi[2])))));
            float ai = fmaf(u[b], hi[0], fmaf( u[b+1], hr[0], fmaf(u[b+2], hi[1], fmaf( u[b+3], hr[1], fmaf(u[b+4], hi[2],  u[b+5]*hr[2])))));
            int ph = (hs*3 + ci)*2, plo = (qsp*3 + ci)*2;
            acc[ph] += ar; acc[ph+1] += ai;
            if      (rm == 0) { acc[plo] += ar; acc[plo+1] += ai; }
            else if (rm == 1) { acc[plo] -= ar; acc[plo+1] -= ai; }
            else if (rm == 2) { acc[plo] -= ai; acc[plo+1] += ar; }
            else              { acc[plo] += ai; acc[plo+1] -= ar; }
        }
    }
}

__device__ __forceinline__ void apply_clover_reg(const Clover32 *__restrict__ cl, const float x[24], float y[24]) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int o = h * 12;
        float d[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) d[i] = __ldg(&cl->d[h][i]);
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            float ar = d[r] * x[o + r*2];
            float ai = d[r] * x[o + r*2 + 1];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                if (c == r) continue;
                int lo = c < r ? c : r, hi = c < r ? r : c;
                int idx = lo * 5 - (lo * (lo - 1)) / 2 + (hi - lo - 1);
                float mr = __ldg(&cl->u[h][idx][0]);
                float mi = __ldg(&cl->u[h][idx][1]);
                if (c < r) mi = -mi;
                float vr = x[o + c*2], vi = x[o + c*2 + 1];
                ar = fmaf(mr, vr, fmaf(-mi, vi, ar));
                ai = fmaf(mr, vi, fmaf( mi, vr, ai));
            }
            y[o + r*2] = ar;
            y[o + r*2 + 1] = ai;
        }
    }
}

// Warp-coalesced mRHS FP32 kernel: layout [site][24][R], thread handles (site, r).
template <int R_TILE>
__global__ void hop_fused_mrhs_f32_k(
    int half, int parity_out, int mode, // mode 0: A_oo^{-1} D_oe, mode 1: A_ee x_e - D_eo tmp_o
    const float *__restrict__ links12, const Clover32 *__restrict__ cl_arr,
    const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const float *__restrict__ x_in, const float *__restrict__ x_diag, float *__restrict__ y_out, int R
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid / R_TILE;
    int r = tid % R_TILE;
    if (s >= half || r >= R) return;
    int base_out = parity_out * half;
    int base_in = (1 - parity_out) * half;
    int id = base_out + s;
    uint8_t wrap = __ldg(twrap + id);
    float acc[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc[i] = 0.0f;

    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int nf = __ldg(fwd + id * 4 + mu);
        int nb = __ldg(bwd + id * 4 + mu);
        float sf = (mu == 0 && (wrap & 1)) ? 0.5f : -0.5f;
        float sb = (mu == 0 && (wrap & 2)) ? 0.5f : -0.5f;
        float u[18], sp[24];
        unpack12_load(links12 + ((size_t)id * 4 + mu) * 12, false, sf, u);
        const float *pf = x_in + (size_t)nf * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __ldg(pf + (size_t)k * R);
        apply_hop_reg(sp, acc, u, mu, false);

        unpack12_load(links12 + ((size_t)(base_in + nb) * 4 + mu) * 12, true, sb, u);
        const float *pb = x_in + (size_t)nb * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __ldg(pb + (size_t)k * R);
        apply_hop_reg(sp, acc, u, mu, true);
    }

    float out[24];
    if (mode == 0) {
        apply_clover_reg(cl_arr + id, acc, out);
    } else {
        float xd[24], cd[24];
        const float *pd = x_diag + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) xd[k] = __ldg(pd + (size_t)k * R);
        apply_clover_reg(cl_arr + id, xd, cd);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = cd[k] - acc[k];
    }
    float *po = y_out + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) po[(size_t)k * R] = out[k];
}

// Per-site-scaled FP16 storage + FP32 FMA register compute kernel (Sol [NUMERICS] scale safeguard).
template <int R_TILE>
__global__ void pack_scaled_fp16_k(int half_vol, int R, const float *__restrict__ in, __half *__restrict__ out_h, float *__restrict__ scale) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid / R_TILE, r = tid % R_TILE;
    if (s >= half_vol || r >= R) return;
    const float *pi = in + (size_t)s * 24 * R + r;
    float mx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 24; ++k) mx = fmaxf(mx, fabsf(pi[(size_t)k * R]));
    float sc = (mx > 0.0f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
    float inv_sc = (mx > 0.0f) ? (32768.0f / mx) : 0.0f;
    scale[(size_t)s * R + r] = sc;
    __half *po = out_h + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) po[(size_t)k * R] = __float2half(pi[(size_t)k * R] * inv_sc);
}

template <int R_TILE>
__global__ void unpack_scaled_fp16_k(int half_vol, int R, const __half *__restrict__ in_h, const float *__restrict__ scale, float *__restrict__ out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid / R_TILE, r = tid % R_TILE;
    if (s >= half_vol || r >= R) return;
    float sc = scale[(size_t)s * R + r];
    const __half *pi = in_h + (size_t)s * 24 * R + r;
    float *po = out + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) po[(size_t)k * R] = __half2float(pi[(size_t)k * R]) * sc;
}

template <int R_TILE>
__global__ void hop_fused_mrhs_fp16_k(
    int half_vol, int parity_out, int mode,
    const __half *__restrict__ links12_h, const Clover32 *__restrict__ cl_arr,
    const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const __half *__restrict__ x_in, const float *__restrict__ x_sc,
    const __half *__restrict__ x_diag, const float *__restrict__ xd_sc,
    __half *__restrict__ y_out, float *__restrict__ y_sc, int R
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid / R_TILE, r = tid % R_TILE;
    if (s >= half_vol || r >= R) return;
    int base_out = parity_out * half_vol, base_in = (1 - parity_out) * half_vol;
    int id = base_out + s;
    uint8_t wrap = __ldg(twrap + id);
    float acc[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc[i] = 0.0f;

    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int nf = __ldg(fwd + id * 4 + mu);
        int nb = __ldg(bwd + id * 4 + mu);
        float sf = ((mu == 0 && (wrap & 1)) ? 0.5f : -0.5f) * __ldg(x_sc + (size_t)nf * R + r);
        float sb = ((mu == 0 && (wrap & 2)) ? 0.5f : -0.5f) * __ldg(x_sc + (size_t)nb * R + r);
        float u[18], sp[24];
        unpack12_load_h(links12_h + ((size_t)id * 4 + mu) * 12, false, sf, u);
        const __half *pf = x_in + (size_t)nf * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __half2float(__ldg(pf + (size_t)k * R));
        apply_hop_reg(sp, acc, u, mu, false);

        unpack12_load_h(links12_h + ((size_t)(base_in + nb) * 4 + mu) * 12, true, sb, u);
        const __half *pb = x_in + (size_t)nb * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __half2float(__ldg(pb + (size_t)k * R));
        apply_hop_reg(sp, acc, u, mu, true);
    }

    float out[24];
    if (mode == 0) {
        apply_clover_reg(cl_arr + id, acc, out);
    } else {
        float xd[24], cd[24];
        float dsc = __ldg(xd_sc + (size_t)s * R + r);
        const __half *pd = x_diag + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) xd[k] = __half2float(__ldg(pd + (size_t)k * R)) * dsc;
        apply_clover_reg(cl_arr + id, xd, cd);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = cd[k] - acc[k];
    }
    float mx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 24; ++k) mx = fmaxf(mx, fabsf(out[k]));
    float sc = (mx > 0.0f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
    float inv_sc = (mx > 0.0f) ? (32768.0f / mx) : 0.0f;
    y_sc[(size_t)s * R + r] = sc;
    __half *po = y_out + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) po[(size_t)k * R] = __float2half(out[k] * inv_sc);
}

// Fair optimized R=1 SoA-site CUDA baseline: layout [24][half] (100% coalesced across 32 sites/warp).
__global__ void hop_fused_single_soa_f32_k(
    int half, int parity_out, int mode,
    const float *__restrict__ links12, const Clover32 *__restrict__ cl_arr,
    const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const float *__restrict__ x_in, const float *__restrict__ x_diag, float *__restrict__ y_out
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= half) return;
    int base_out = parity_out * half, base_in = (1 - parity_out) * half;
    int id = base_out + s;
    uint8_t wrap = __ldg(twrap + id);
    float acc[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int nf = __ldg(fwd + id * 4 + mu);
        int nb = __ldg(bwd + id * 4 + mu);
        float sf = (mu == 0 && (wrap & 1)) ? 0.5f : -0.5f;
        float sb = (mu == 0 && (wrap & 2)) ? 0.5f : -0.5f;
        float u[18], sp[24];
        unpack12_load(links12 + ((size_t)id * 4 + mu) * 12, false, sf, u);
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __ldg(x_in + (size_t)k * half + nf);
        apply_hop_reg(sp, acc, u, mu, false);

        unpack12_load(links12 + ((size_t)(base_in + nb) * 4 + mu) * 12, true, sb, u);
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __ldg(x_in + (size_t)k * half + nb);
        apply_hop_reg(sp, acc, u, mu, true);
    }
    float out[24];
    if (mode == 0) {
        apply_clover_reg(cl_arr + id, acc, out);
    } else {
        float xd[24], cd[24];
        #pragma unroll
        for (int k = 0; k < 24; ++k) xd[k] = __ldg(x_diag + (size_t)k * half + s);
        apply_clover_reg(cl_arr + id, xd, cd);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = cd[k] - acc[k];
    }
    #pragma unroll
    for (int k = 0; k < 24; ++k) y_out[(size_t)k * half + s] = out[k];
}

extern "C" {

DiracGpuCtx* dirac_gpu_create(
    int lt, int lx, int ly, int lz,
    const float *links12_f32, const Clover32 *cl_f32, const Clover32 *cl_inv_f32,
    const int *fwd, const int *bwd, const uint8_t *twrap
) {
    DiracGpuCtx *ctx = new DiracGpuCtx();
    ctx->lt = lt; ctx->lx = lx; ctx->ly = ly; ctx->lz = lz;
    ctx->vol = lt * lx * ly * lz;
    ctx->half_vol = ctx->vol / 2;
    size_t l_n = (size_t)ctx->vol * 4 * 12;
    CK(cudaStreamCreate(&ctx->stream));
    CK(cudaMalloc(&ctx->d_links12, l_n * sizeof(float)));
    CK(cudaMalloc(&ctx->d_links12_h, l_n * sizeof(__half)));
    CK(cudaMalloc(&ctx->d_cl, (size_t)ctx->vol * sizeof(Clover32)));
    CK(cudaMalloc(&ctx->d_cl_inv, (size_t)ctx->vol * sizeof(Clover32)));
    CK(cudaMalloc(&ctx->d_fwd, (size_t)ctx->vol * 4 * sizeof(int)));
    CK(cudaMalloc(&ctx->d_bwd, (size_t)ctx->vol * 4 * sizeof(int)));
    CK(cudaMalloc(&ctx->d_twrap, (size_t)ctx->vol * sizeof(uint8_t)));
    CK(cudaMemcpyAsync(ctx->d_links12, links12_f32, l_n * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_cl, cl_f32, (size_t)ctx->vol * sizeof(Clover32), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_cl_inv, cl_inv_f32, (size_t)ctx->vol * sizeof(Clover32), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_fwd, fwd, (size_t)ctx->vol * 4 * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_bwd, bwd, (size_t)ctx->vol * 4 * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_twrap, twrap, (size_t)ctx->vol * sizeof(uint8_t), cudaMemcpyHostToDevice, ctx->stream));
    f32_to_f16_arr<<<(l_n + 255) / 256, 256, 0, ctx->stream>>>(ctx->d_links12, ctx->d_links12_h, l_n);
    CK(cudaStreamSynchronize(ctx->stream));
    return ctx;
}

void dirac_gpu_destroy(DiracGpuCtx *ctx) {
    if (!ctx) return;
    cudaFree(ctx->d_links12); cudaFree(ctx->d_links12_h);
    cudaFree(ctx->d_cl); cudaFree(ctx->d_cl_inv);
    cudaFree(ctx->d_fwd); cudaFree(ctx->d_bwd); cudaFree(ctx->d_twrap);
    cudaStreamDestroy(ctx->stream);
    delete ctx;
}

// Run `iters` device-resident Schur matvecs (`mode`: 0=f32, 1=scaled-fp16, 2=fair R=1 SoA) and return avg ms/op.
// Also copies final `y_out` back to host if non-null (for correctness verification).
int dirac_gpu_bench_schur(
    DiracGpuCtx *ctx, int R, int prec_mode, int iters,
    const float *h_x, float *h_y, double *out_ms_per_op
) {
    if (!ctx || R <= 0 || iters <= 0) return -1;
    size_t n_f = (size_t)ctx->half_vol * 24 * R;
    float *d_x = nullptr, *d_y = nullptr, *d_t = nullptr;
    CK_INT(cudaMalloc(&d_x, n_f * sizeof(float)));
    CK_INT(cudaMalloc(&d_y, n_f * sizeof(float)));
    CK_INT(cudaMalloc(&d_t, n_f * sizeof(float)));
    CK_INT(cudaMemcpyAsync(d_x, h_x, n_f * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));

    cudaEvent_t ev0, ev1;
    CK_INT(cudaEventCreate(&ev0)); CK_INT(cudaEventCreate(&ev1));
    int blk = 128;
    if (prec_mode == 2) { // Fair R=1 SoA-site baseline
        int grd = (ctx->half_vol + blk - 1) / blk;
        auto run1 = [&]() {
            hop_fused_single_soa_f32_k<<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t);
            hop_fused_single_soa_f32_k<<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y);
        };
        for (int i = 0; i < 3; ++i) run1();
        CK_INT(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) run1();
        CK_INT(cudaEventRecord(ev1, ctx->stream));
    } else if (prec_mode == 0) { // FP32 mRHS
        int rtile = (R <= 8) ? 8 : (R <= 16 ? 16 : 32);
        auto launch = [&](int R_cur, int off_r) {
            (void)off_r;
            size_t tot = (size_t)ctx->half_vol * rtile;
            int grd = (int)((tot + blk - 1) / blk);
            if (rtile == 8) {
                hop_fused_mrhs_f32_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, R_cur);
                hop_fused_mrhs_f32_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, R_cur);
            } else if (rtile == 16) {
                hop_fused_mrhs_f32_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, R_cur);
                hop_fused_mrhs_f32_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, R_cur);
            } else {
                hop_fused_mrhs_f32_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, R_cur);
                hop_fused_mrhs_f32_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, R_cur);
            }
        };
        for (int i = 0; i < 3; ++i) launch(R, 0);
        CK_INT(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) launch(R, 0);
        CK_INT(cudaEventRecord(ev1, ctx->stream));
    } else { // Scaled-FP16 storage + FP32 FMA registers
        int rtile = (R <= 8) ? 8 : (R <= 16 ? 16 : 32);
        size_t n_sc = (size_t)ctx->half_vol * R;
        __half *hx, *ht, *hy; float *sx, *st, *sy;
        CK_INT(cudaMalloc(&hx, n_f * sizeof(__half))); CK_INT(cudaMalloc(&ht, n_f * sizeof(__half))); CK_INT(cudaMalloc(&hy, n_f * sizeof(__half)));
        CK_INT(cudaMalloc(&sx, n_sc * sizeof(float))); CK_INT(cudaMalloc(&st, n_sc * sizeof(float))); CK_INT(cudaMalloc(&sy, n_sc * sizeof(float)));
        int grd = (int)(((size_t)ctx->half_vol * rtile + blk - 1) / blk);
        if (rtile == 8) pack_scaled_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        else if (rtile == 16) pack_scaled_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        else pack_scaled_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        auto launch16 = [&]() {
            if (rtile == 8) {
                hop_fused_mrhs_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, R);
                hop_fused_mrhs_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, R);
            } else if (rtile == 16) {
                hop_fused_mrhs_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, R);
                hop_fused_mrhs_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, R);
            } else {
                hop_fused_mrhs_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, R);
                hop_fused_mrhs_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, R);
            }
        };
        for (int i = 0; i < 3; ++i) launch16();
        CK_INT(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) launch16();
        CK_INT(cudaEventRecord(ev1, ctx->stream));
        if (h_y) {
            if (rtile == 8) unpack_scaled_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, hy, sy, d_y);
            else if (rtile == 16) unpack_scaled_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, hy, sy, d_y);
            else unpack_scaled_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, hy, sy, d_y);
        }
        CK_INT(cudaStreamSynchronize(ctx->stream));
        cudaFree(hx); cudaFree(ht); cudaFree(hy); cudaFree(sx); cudaFree(st); cudaFree(sy);
    }

    CK_INT(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK_INT(cudaEventElapsedTime(&ms, ev0, ev1));
    if (out_ms_per_op) *out_ms_per_op = (double)ms / (double)iters;
    if (h_y) CK_INT(cudaMemcpyAsync(h_y, d_y, n_f * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream));
    CK_INT(cudaStreamSynchronize(ctx->stream));
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    return 0;
}

} // extern "C"

// --- Device-Resident RTX 5080 Mixed-Precision Even-Odd Solvers (Single SoA & mRHS FP32 / Scaled-FP16) ---

// Scaled-FP16 input + FP16 links -> FP32 output fused Schur second pass (eliminates unpack kernel!).
template <int R_TILE>
__global__ void hop_fused_mrhs_fp16_to_f32_k(
    int half_vol,
    const __half *__restrict__ links12_h, const Clover32 *__restrict__ cl_arr,
    const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const __half *__restrict__ x_in, const float *__restrict__ x_sc,
    const float *__restrict__ x_diag_f32, float *__restrict__ y_out_f32, int R
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid / R_TILE, r = tid % R_TILE;
    if (s >= half_vol || r >= R) return;
    int id = s;
    uint8_t wrap = __ldg(twrap + id);
    float acc[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int nf = __ldg(fwd + id * 4 + mu), nb = __ldg(bwd + id * 4 + mu);
        float sf = ((mu == 0 && (wrap & 1)) ? 0.5f : -0.5f) * __ldg(x_sc + (size_t)nf * R + r);
        float sb = ((mu == 0 && (wrap & 2)) ? 0.5f : -0.5f) * __ldg(x_sc + (size_t)nb * R + r);
        float u[18], sp[24];
        unpack12_load_h(links12_h + ((size_t)id * 4 + mu) * 12, false, sf, u);
        const __half *pf = x_in + (size_t)nf * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __half2float(__ldg(pf + (size_t)k * R));
        apply_hop_reg(sp, acc, u, mu, false);
        unpack12_load_h(links12_h + ((size_t)(half_vol + nb) * 4 + mu) * 12, true, sb, u);
        const __half *pb = x_in + (size_t)nb * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __half2float(__ldg(pb + (size_t)k * R));
        apply_hop_reg(sp, acc, u, mu, true);
    }
    float xd[24], cd[24];
    const float *pd = x_diag_f32 + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) xd[k] = __ldg(pd + (size_t)k * R);
    apply_clover_reg(cl_arr + id, xd, cd);
    float *po = y_out_f32 + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) po[(size_t)k * R] = cd[k] - acc[k];
}

// Per-RHS FP64 complex inner product <a, b> and norm2 <a, a> on layout [site][24][R] (or R=1 SoA [24][half]).
__global__ void dot_norm_mrhs_k(
    int half_vol, int R, int is_soa1,
    const float *__restrict__ a, const float *__restrict__ b, double *__restrict__ out_ri
) {
    // One grid per RHS: blockIdx.y = r, blockIdx.x tiles sites
    int r = blockIdx.y;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    double sr = 0.0, si = 0.0;
    if (s < half_vol) {
        if (is_soa1) {
            #pragma unroll
            for (int kc = 0; kc < 12; ++kc) {
                double ar = (double)a[(size_t)(kc*2) * half_vol + s];
                double ai = (double)a[(size_t)(kc*2+1) * half_vol + s];
                double br = b ? (double)b[(size_t)(kc*2) * half_vol + s] : ar;
                double bi = b ? (double)b[(size_t)(kc*2+1) * half_vol + s] : ai;
                sr += ar*br + ai*bi; si += ar*bi - ai*br;
            }
        } else {
            const float *pa = a + (size_t)s * 24 * R + r;
            const float *pb = b ? (b + (size_t)s * 24 * R + r) : pa;
            #pragma unroll
            for (int kc = 0; kc < 12; ++kc) {
                double ar = (double)pa[(size_t)(kc*2) * R], ai = (double)pa[(size_t)(kc*2+1) * R];
                double br = (double)pb[(size_t)(kc*2) * R], bi = (double)pb[(size_t)(kc*2+1) * R];
                sr += ar*br + ai*bi; si += ar*bi - ai*br;
            }
        }
    }
    // Warp reduce in FP64
    for (int off = 16; off > 0; off >>= 1) {
        sr += __shfl_down_sync(0xffffffff, sr, off);
        si += __shfl_down_sync(0xffffffff, si, off);
    }
    __shared__ double sh_r[8], sh_i[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sh_r[warp] = sr; sh_i[warp] = si; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tr = 0.0, ti = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) { tr += sh_r[w]; ti += sh_i[w]; }
        atomicAdd(&out_ri[r * 2], tr);
        if (b) atomicAdd(&out_ri[r * 2 + 1], ti);
    }
}

__global__ void bicg_p_upd_k(
    int half_vol, int R, int is_soa1,
    const float *__restrict__ r_v, const float *__restrict__ vv, float *__restrict__ p,
    const double *__restrict__ om_ri, const double *__restrict__ bt_ri, const uint8_t *__restrict__ act
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)half_vol * 12 * R;
    if (tid >= tot) return;
    int r = is_soa1 ? 0 : (int)(tid % R);
    size_t idx_re, idx_im;
    if (is_soa1) {
        int s = (int)(tid % half_vol), kc = (int)(tid / half_vol);
        idx_re = (size_t)(kc * 2) * half_vol + s; idx_im = (size_t)(kc * 2 + 1) * half_vol + s;
    } else {
        size_t q = tid / R; int kc = (int)(q % 12), s = (int)(q / 12);
        idx_re = ((size_t)s * 24 + kc * 2) * R + r; idx_im = idx_re + R;
    }
    if (!act[r]) { p[idx_re] = 0.0f; p[idx_im] = 0.0f; return; }
    float omr = (float)om_ri[r*2], omi = (float)om_ri[r*2+1];
    float btr = (float)bt_ri[r*2], bti = (float)bt_ri[r*2+1];
    float pr = p[idx_re] - (omr * vv[idx_re] - omi * vv[idx_im]);
    float pi = p[idx_im] - (omr * vv[idx_im] + omi * vv[idx_re]);
    p[idx_re] = r_v[idx_re] + (btr * pr - bti * pi);
    p[idx_im] = r_v[idx_im] + (btr * pi + bti * pr);
}

__global__ void bicg_s_upd_k(
    int half_vol, int R, int is_soa1,
    const float *__restrict__ r_v, const float *__restrict__ vv, float *__restrict__ s_v,
    const double *__restrict__ al_ri
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)half_vol * 12 * R;
    if (tid >= tot) return;
    int r = is_soa1 ? 0 : (int)(tid % R);
    size_t idx_re, idx_im;
    if (is_soa1) {
        int s = (int)(tid % half_vol), kc = (int)(tid / half_vol);
        idx_re = (size_t)(kc * 2) * half_vol + s; idx_im = (size_t)(kc * 2 + 1) * half_vol + s;
    } else {
        size_t q = tid / R; int kc = (int)(q % 12), s = (int)(q / 12);
        idx_re = ((size_t)s * 24 + kc * 2) * R + r; idx_im = idx_re + R;
    }
    float alr = (float)al_ri[r*2], ali = (float)al_ri[r*2+1];
    s_v[idx_re] = r_v[idx_re] - (alr * vv[idx_re] - ali * vv[idx_im]);
    s_v[idx_im] = r_v[idx_im] - (alr * vv[idx_im] + ali * vv[idx_re]);
}

__global__ void bicg_xr_upd_k(
    int half_vol, int R, int is_soa1,
    const float *__restrict__ p, const float *__restrict__ s_v, const float *__restrict__ t_v,
    float *__restrict__ dx, float *__restrict__ r_v,
    const double *__restrict__ al_ri, const double *__restrict__ om_ri, const uint8_t *__restrict__ act
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)half_vol * 12 * R;
    if (tid >= tot) return;
    int r = is_soa1 ? 0 : (int)(tid % R);
    if (!act[r]) return;
    size_t idx_re, idx_im;
    if (is_soa1) {
        int s = (int)(tid % half_vol), kc = (int)(tid / half_vol);
        idx_re = (size_t)(kc * 2) * half_vol + s; idx_im = (size_t)(kc * 2 + 1) * half_vol + s;
    } else {
        size_t q = tid / R; int kc = (int)(q % 12), s = (int)(q / 12);
        idx_re = ((size_t)s * 24 + kc * 2) * R + r; idx_im = idx_re + R;
    }
    float alr = (float)al_ri[r*2], ali = (float)al_ri[r*2+1];
    float omr = (float)om_ri[r*2], omi = (float)om_ri[r*2+1];
    dx[idx_re] += (alr * p[idx_re] - ali * p[idx_im]) + (omr * s_v[idx_re] - omi * s_v[idx_im]);
    dx[idx_im] += (alr * p[idx_im] + ali * p[idx_re]) + (omr * s_v[idx_im] + omi * s_v[idx_re]);
    r_v[idx_re] = s_v[idx_re] - (omr * t_v[idx_re] - omi * t_v[idx_im]);
    r_v[idx_im] = s_v[idx_im] - (omr * t_v[idx_im] + omi * t_v[idx_re]);
}

extern "C" {

// Solve one inner BiCGStab cycle on device (up to `max_inner` matvecs to `inner_tol`), returning dx in `h_dx`.
// `prec_mode`: 0=FP32 mRHS, 1=Scaled-FP16 mRHS (FP32 Krylov + FP16 Dslash), 2=Fair R=1 SoA FP32.
int dirac_gpu_bicgstab_inner(
    DiracGpuCtx *ctx, int R, int prec_mode, int max_inner, double inner_tol,
    const float *h_r0, float *h_dx, int *out_matvecs, double *out_ms
) {
    if (!ctx || R <= 0 || R > 32) return -1;
    int is_soa1 = (prec_mode == 2) ? 1 : 0;
    size_t nf = (size_t)ctx->half_vol * 24 * R;
    float *d_r, *d_r0, *d_p, *d_v, *d_s, *d_t, *d_dx, *d_to;
    CK_INT(cudaMalloc(&d_r, nf*4)); CK_INT(cudaMalloc(&d_r0, nf*4)); CK_INT(cudaMalloc(&d_p, nf*4));
    CK_INT(cudaMalloc(&d_v, nf*4)); CK_INT(cudaMalloc(&d_s, nf*4)); CK_INT(cudaMalloc(&d_t, nf*4));
    CK_INT(cudaMalloc(&d_dx, nf*4)); CK_INT(cudaMalloc(&d_to, nf*4));
    __half *d_hx = nullptr, *d_ht = nullptr; float *d_sx = nullptr, *d_st = nullptr;
    if (prec_mode == 1) {
        size_t nsc = (size_t)ctx->half_vol * R;
        CK_INT(cudaMalloc(&d_hx, nf*2)); CK_INT(cudaMalloc(&d_ht, nf*2));
        CK_INT(cudaMalloc(&d_sx, nsc*4)); CK_INT(cudaMalloc(&d_st, nsc*4));
    }
    double *d_red, *d_al, *d_om, *d_bt; uint8_t *d_act;
    CK_INT(cudaMalloc(&d_red, 64*8)); CK_INT(cudaMalloc(&d_al, 64*8));
    CK_INT(cudaMalloc(&d_om, 64*8)); CK_INT(cudaMalloc(&d_bt, 64*8)); CK_INT(cudaMalloc(&d_act, 32));

    CK_INT(cudaMemcpyAsync(d_r, h_r0, nf*4, cudaMemcpyHostToDevice, ctx->stream));
    CK_INT(cudaMemcpyAsync(d_r0, d_r, nf*4, cudaMemcpyDeviceToDevice, ctx->stream));
    CK_INT(cudaMemsetAsync(d_p, 0, nf*4, ctx->stream));
    CK_INT(cudaMemsetAsync(d_v, 0, nf*4, ctx->stream));
    CK_INT(cudaMemsetAsync(d_dx, 0, nf*4, ctx->stream));

    double rho[64], al[64], om[64], bt[64], h_red[64], h_red2[64];
    uint8_t act[32];
    for (int r = 0; r < R; ++r) {
        rho[r*2]=1; rho[r*2+1]=0; al[r*2]=1; al[r*2+1]=0; om[r*2]=1; om[r*2+1]=0;
        act[r] = 1;
    }
    auto cdiv_d = [](double ar, double ai, double br, double bi, double &or_, double &oi) {
        double d = br*br + bi*bi;
        if (d < 1e-60) { or_ = 0; oi = 0; } else { or_ = (ar*br + ai*bi)/d; oi = (ai*br - ar*bi)/d; }
    };
    auto cmul_d = [](double ar, double ai, double br, double bi, double &or_, double &oi) {
        or_ = ar*br - ai*bi; oi = ar*bi + ai*br;
    };

    int rtile = (R <= 8) ? 8 : (R <= 16 ? 16 : 32);
    int blk = 128;
    int grd_op = is_soa1 ? ((ctx->half_vol + blk - 1)/blk) : (int)(((size_t)ctx->half_vol * rtile + blk - 1)/blk);
    int grd_vec = (int)(((size_t)ctx->half_vol * 12 * R + 255) / 256);
    dim3 grd_red((ctx->half_vol + 255) / 256, R);

    auto apply_op = [&](const float *xin, float *yout) {
        if (is_soa1) {
            hop_fused_single_soa_f32_k<<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to);
            hop_fused_single_soa_f32_k<<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout);
        } else if (prec_mode == 0) {
            if (rtile == 8) {
                hop_fused_mrhs_f32_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, R);
                hop_fused_mrhs_f32_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, R);
            } else if (rtile == 16) {
                hop_fused_mrhs_f32_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, R);
                hop_fused_mrhs_f32_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, R);
            } else {
                hop_fused_mrhs_f32_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, R);
                hop_fused_mrhs_f32_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, R);
            }
        } else {
            if (rtile == 8) {
                pack_scaled_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, R);
                hop_fused_mrhs_fp16_to_f32_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, xin, yout, R);
            } else if (rtile == 16) {
                pack_scaled_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, R);
                hop_fused_mrhs_fp16_to_f32_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, xin, yout, R);
            } else {
                pack_scaled_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, R);
                hop_fused_mrhs_fp16_to_f32_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, xin, yout, R);
            }
        }
    };
    auto dot_dev = [&](const float *a, const float *b, double *out_h) {
        cudaMemsetAsync(d_red, 0, R * 16, ctx->stream);
        dot_norm_mrhs_k<<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, a, b, d_red);
        cudaMemcpyAsync(out_h, d_red, R * 16, cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
    };

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, ctx->stream);
    int matvecs = 0;
    while (matvecs < max_inner) {
        dot_dev(d_r0, d_r, h_red);
        int any_act = 0;
        for (int r = 0; r < R; ++r) {
            if (!act[r]) { bt[r*2]=0; bt[r*2+1]=0; continue; }
            if (hypot(h_red[r*2], h_red[r*2+1]) < 1e-30) { act[r]=0; bt[r*2]=0; bt[r*2+1]=0; continue; }
            double q1r, q1i, q2r, q2i;
            cdiv_d(h_red[r*2], h_red[r*2+1], rho[r*2], rho[r*2+1], q1r, q1i);
            cdiv_d(al[r*2], al[r*2+1], om[r*2], om[r*2+1], q2r, q2i);
            cmul_d(q1r, q1i, q2r, q2i, bt[r*2], bt[r*2+1]);
            any_act = 1;
        }
        if (!any_act) break;
        cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(d_bt, bt, R*16, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(d_act, act, R, cudaMemcpyHostToDevice, ctx->stream);
        bicg_p_upd_k<<<grd_vec, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_r, d_v, d_p, d_om, d_bt, d_act);
        apply_op(d_p, d_v); matvecs++;
        dot_dev(d_r0, d_v, h_red2);
        for (int r = 0; r < R; ++r) {
            if (!act[r] || hypot(h_red2[r*2], h_red2[r*2+1]) < 1e-30) { act[r]=0; al[r*2]=0; al[r*2+1]=0; }
            else cdiv_d(h_red[r*2], h_red[r*2+1], h_red2[r*2], h_red2[r*2+1], al[r*2], al[r*2+1]);
        }
        cudaMemcpyAsync(d_al, al, R*16, cudaMemcpyHostToDevice, ctx->stream);
        bicg_s_upd_k<<<grd_vec, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_r, d_v, d_s, d_al);
        apply_op(d_s, d_t); matvecs++;
        dot_dev(d_t, d_s, h_red2);
        double h_tt[64]; dot_dev(d_t, nullptr, h_tt);
        for (int r = 0; r < R; ++r) {
            if (!act[r] || h_tt[r*2] < 1e-30) { om[r*2]=0; om[r*2+1]=0; }
            else { om[r*2] = h_red2[r*2]/h_tt[r*2]; om[r*2+1] = h_red2[r*2+1]/h_tt[r*2]; }
        }
        cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(d_act, act, R, cudaMemcpyHostToDevice, ctx->stream);
        bicg_xr_upd_k<<<grd_vec, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act);
        double h_rn[64]; dot_dev(d_r, nullptr, h_rn);
        int rem = 0;
        for (int r = 0; r < R; ++r) {
            if (!act[r]) continue;
            rho[r*2] = h_red[r*2]; rho[r*2+1] = h_red[r*2+1];
            if (sqrt(h_rn[r*2]) <= inner_tol || hypot(om[r*2], om[r*2+1]) < 1e-30) act[r] = 0;
            else rem = 1;
        }
        if (!rem) break;
    }
    cudaEventRecord(ev1, ctx->stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (out_matvecs) *out_matvecs = matvecs;
    if (out_ms) *out_ms = (double)ms;
    CK_INT(cudaMemcpyAsync(h_dx, d_dx, nf*4, cudaMemcpyDeviceToHost, ctx->stream));
    CK_INT(cudaStreamSynchronize(ctx->stream));
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_r); cudaFree(d_r0); cudaFree(d_p); cudaFree(d_v); cudaFree(d_s); cudaFree(d_t); cudaFree(d_dx); cudaFree(d_to);
    if (d_hx) { cudaFree(d_hx); cudaFree(d_ht); cudaFree(d_sx); cudaFree(d_st); }
    cudaFree(d_red); cudaFree(d_al); cudaFree(d_om); cudaFree(d_bt); cudaFree(d_act);
    return 0;
}

} // extern "C"
