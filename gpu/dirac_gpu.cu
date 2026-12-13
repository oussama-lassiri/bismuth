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
