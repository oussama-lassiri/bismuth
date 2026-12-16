// Bismuth RTX 5080 (Blackwell sm_120) Multi-RHS 4D Wilson-Clover CUDA Engine.
// 100% device-resident mixed-precision f64/f32/scaled-f16 solvers + coalesced reductions +
// fair SoA-site R=1 baseline. Exact openQCD 2.4.3 chiral basis & anti-periodic time BC.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <mutex>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

struct Clover32 { float d[2][6]; float u[2][15][2]; };
struct Clover64 { double d[2][6]; double u[2][15][2]; };
struct Clover16 { float sc; __half d[2][6]; __half u[2][15][2]; };
static_assert(sizeof(Clover16) == 148 && offsetof(Clover16, d) == 4 && offsetof(Clover16, u) == 28, "Clover16 half2 alignment");

struct DiracGpuCtx {
    int lt, lx, ly, lz, vol, half_vol;
    float  *d_links12;    // [vol * 4 * 12]
    double *d_links12_64; // [vol * 4 * 12]
    __half *d_links12_h;  // [vol * 4 * 12]
    Clover32 *d_cl, *d_cl_inv;
    Clover16 *d_cl_inv_h;
    Clover64 *d_cl64, *d_cl64_inv;
    int *d_fwd, *d_bwd;
    uint8_t *d_twrap;
    cudaStream_t stream;
    std::mutex mtx; // serialises every user of `stream` and of the ws_* workspace below
    int ws_R; bool ws_fp16; // persistent solver workspace, sized for ws_R RHS (fp16 buffers iff ws_fp16)
    double *ws_bt64, *ws_xe64, *ws_r64; float *ws_pool; __half *ws_hx, *ws_ht; float *ws_sx, *ws_st;
    double *ws_red, *ws_n2, *ws_al, *ws_om, *ws_bt, *ws_sc, *ws_invsc; uint8_t *ws_act;
    cudaEvent_t ws_ev0, ws_ev1; double *ws_h_pin; // pinned host staging, ws_R * half_vol * 24 doubles
    cudaStream_t stream_xfer; double *ws_be64, *ws_bo64, *ws_xo64, *ws_stage64; cudaEvent_t ws_ev_h2d, ws_ev_d2h; // full solve + copy stream
    cublasHandle_t cublas; // lazily created by dirac_gpu_distill_slice, bound to `stream`
};

#define CK_FAIL(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    goto fail; } } while(0)

#define CK_CLEAN(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    rc = -2; goto cleanup; } } while(0)

__global__ void pack_cl16_k(const Clover32 *__restrict__ in, Clover16 *__restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float mx = 0.0f;
    for (int h = 0; h < 2; ++h) {
        for (int k = 0; k < 6; ++k) mx = fmaxf(mx, fabsf(in[i].d[h][k]));
        for (int k = 0; k < 15; ++k) { mx = fmaxf(mx, fabsf(in[i].u[h][k][0])); mx = fmaxf(mx, fabsf(in[i].u[h][k][1])); }
    }
    float sc = (mx > 1e-30f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
    float inv = (mx > 1e-30f) ? (32768.0f / mx) : 0.0f;
    out[i].sc = sc;
    for (int h = 0; h < 2; ++h) {
        for (int k = 0; k < 6; ++k) out[i].d[h][k] = __float2half(in[i].d[h][k] * inv);
        for (int k = 0; k < 15; ++k) { out[i].u[h][k][0] = __float2half(in[i].u[h][k][0] * inv); out[i].u[h][k][1] = __float2half(in[i].u[h][k][1] * inv); }
    }
}

__global__ void f32_to_f16_arr(const float *__restrict__ in, __half *__restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

template <typename T>
__device__ __forceinline__ void unpack12_t(const T *__restrict__ p, bool dag, T s, T u[18]) {
    T a[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) a[i] = __ldg(p + i);
    auto cm = [](T ar, T ai, T br, T bi, T cr, T ci, T dr, T di, T &or_, T &oi) {
        or_ = (ar*br - ai*bi) - (cr*dr - ci*di);
        oi  = -((ar*bi + ai*br) - (cr*di + ci*dr));
    };
    T c0r, c0i, c1r, c1i, c2r, c2i;
    cm(a[2],a[3], a[10],a[11], a[4],a[5], a[8],a[9], c0r, c0i);
    cm(a[4],a[5], a[6],a[7],   a[0],a[1], a[10],a[11], c1r, c1i);
    cm(a[0],a[1], a[8],a[9],   a[2],a[3], a[6],a[7], c2r, c2i);
    T raw[18] = {a[0],a[1],a[2],a[3],a[4],a[5], a[6],a[7],a[8],a[9],a[10],a[11], c0r,c0i,c1r,c1i,c2r,c2i};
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

__device__ __forceinline__ void unpack12_h(const __half *__restrict__ p, bool dag, float s, float u[18]) {
    float a[12];
    const __half2 *p2 = reinterpret_cast<const __half2*>(p);
    #pragma unroll
    for (int i = 0; i < 6; ++i) { float2 v = __half22float2(__ldg(p2 + i)); a[2*i] = v.x; a[2*i+1] = v.y; }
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

template <typename T>
__device__ __forceinline__ void apply_hop_reg(const T src[24], T acc[24], const T u[18], int mu, bool plus) {
    static const int Q0[4] = {2, 3, 3, 2};
    static const int Q1[4] = {3, 2, 2, 3};
    static const int PM[4][2][2] = { {{0,0},{1,1}}, {{2,2},{3,3}}, {{0,1},{1,0}}, {{2,3},{3,2}} };
    static const int RM[4][2][2] = { {{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}} };
    int pl = plus ? 1 : 0;
    #pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        int qsp = (hs == 0) ? Q0[mu] : Q1[mu];
        int pm = PM[mu][pl][hs], rm = RM[mu][pl][hs];
        T hr[3], hi[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            T pr = src[(hs*3 + c)*2], pi = src[(hs*3 + c)*2 + 1];
            T qr = src[(qsp*3 + c)*2], qi = src[(qsp*3 + c)*2 + 1];
            if      (pm == 0) { hr[c] = pr + qr; hi[c] = pi + qi; }
            else if (pm == 1) { hr[c] = pr - qr; hi[c] = pi - qi; }
            else if (pm == 2) { hr[c] = pr - qi; hi[c] = pi + qr; }
            else              { hr[c] = pr + qi; hi[c] = pi - qr; }
        }
        #pragma unroll
        for (int ci = 0; ci < 3; ++ci) {
            int b = ci * 6;
            T ar = u[b]*hr[0] - u[b+1]*hi[0] + u[b+2]*hr[1] - u[b+3]*hi[1] + u[b+4]*hr[2] - u[b+5]*hi[2];
            T ai = u[b]*hi[0] + u[b+1]*hr[0] + u[b+2]*hi[1] + u[b+3]*hr[1] + u[b+4]*hi[2] + u[b+5]*hr[2];
            int ph = (hs*3 + ci)*2, plo = (qsp*3 + ci)*2;
            acc[ph] += ar; acc[ph+1] += ai;
            if      (rm == 0) { acc[plo] += ar; acc[plo+1] += ai; }
            else if (rm == 1) { acc[plo] -= ar; acc[plo+1] -= ai; }
            else if (rm == 2) { acc[plo] -= ai; acc[plo+1] += ar; }
            else              { acc[plo] += ai; acc[plo+1] -= ar; }
        }
    }
}

__device__ __forceinline__ void apply_clover_reg(const Clover16 *__restrict__ cl, const float x[24], float y[24]) {
    float sc = __ldg(&cl->sc);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int o = h * 12;
        float d[6];
        const __half2 *dp = reinterpret_cast<const __half2*>(&cl->d[h][0]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) { float2 v = __half22float2(__ldg(dp + i)); d[2*i] = v.x; d[2*i+1] = v.y; }
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            float ar = d[r] * x[o + r*2], ai = d[r] * x[o + r*2 + 1];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                if (c == r) continue;
                int lo = c < r ? c : r, hi = c < r ? r : c;
                int idx = lo * 5 - (lo * (lo - 1)) / 2 + (hi - lo - 1);
                float2 m = __half22float2(__ldg(reinterpret_cast<const __half2*>(&cl->u[h][idx][0])));
                float mr = m.x, mi = (c < r) ? -m.y : m.y;
                float vr = x[o + c*2], vi = x[o + c*2 + 1];
                ar += mr * vr - mi * vi;
                ai += mr * vi + mi * vr;
            }
            y[o + r*2] = ar * sc; y[o + r*2 + 1] = ai * sc;
        }
    }
}

template <typename T, typename ClT>
__device__ __forceinline__ void apply_clover_reg(const ClT *__restrict__ cl, const T x[24], T y[24]) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int o = h * 12;
        T d[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) d[i] = __ldg(&cl->d[h][i]);
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            T ar = d[r] * x[o + r*2], ai = d[r] * x[o + r*2 + 1];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                if (c == r) continue;
                int lo = c < r ? c : r, hi = c < r ? r : c;
                int idx = lo * 5 - (lo * (lo - 1)) / 2 + (hi - lo - 1);
                T mr = __ldg(&cl->u[h][idx][0]), mi = __ldg(&cl->u[h][idx][1]);
                if (c < r) mi = -mi;
                T vr = x[o + c*2], vi = x[o + c*2 + 1];
                ar += mr * vr - mi * vi;
                ai += mr * vi + mi * vr;
            }
            y[o + r*2] = ar; y[o + r*2 + 1] = ai;
        }
    }
}

// Generic coalesced mRHS Schur kernel for both FP32 and FP64 (`[site][24][R]` or SoA-1 `[24][half]` when R_TILE==1).
template <typename T, typename ClT, int R_TILE>
__global__ void hop_fused_mrhs_k(
    int half_vol, int parity_out, int mode,
    const T *__restrict__ links12, const ClT *__restrict__ cl_arr,
    const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const T *__restrict__ x_in, const T *__restrict__ x_diag, T *__restrict__ y_out, int R
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = (R_TILE == 1) ? tid : (tid / R_TILE);
    int r = (R_TILE == 1) ? 0   : (tid % R_TILE);
    if (s >= half_vol || r >= R) return;
    int base_out = parity_out * half_vol, base_in = (1 - parity_out) * half_vol;
    int id = base_out + s;
    uint8_t wrap = __ldg(twrap + id);
    T acc[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc[i] = (T)0;

    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int nf = __ldg(fwd + id * 4 + mu), nb = __ldg(bwd + id * 4 + mu);
        T sf = ((wrap & 4) || (mu == 0 && (wrap & 8))) ? (T)0.0 : ((mu == 0 && (wrap & 1)) ? (T)0.5 : (T)-0.5);
        T sb = ((wrap & 4) || (mu == 0 && (wrap & 16))) ? (T)0.0 : ((mu == 0 && (wrap & 2)) ? (T)0.5 : (T)-0.5);
        T u[18], sp[24];
        unpack12_t(links12 + ((size_t)id * 4 + mu) * 12, false, sf, u);
        if (R_TILE == 1) {
            #pragma unroll
            for (int k = 0; k < 24; ++k) sp[k] = __ldg(x_in + (size_t)k * half_vol + nf);
        } else {
            const T *pf = x_in + (size_t)nf * 24 * R + r;
            #pragma unroll
            for (int k = 0; k < 24; ++k) sp[k] = __ldg(pf + (size_t)k * R);
        }
        apply_hop_reg(sp, acc, u, mu, false);

        unpack12_t(links12 + ((size_t)(base_in + nb) * 4 + mu) * 12, true, sb, u);
        if (R_TILE == 1) {
            #pragma unroll
            for (int k = 0; k < 24; ++k) sp[k] = __ldg(x_in + (size_t)k * half_vol + nb);
        } else {
            const T *pb = x_in + (size_t)nb * 24 * R + r;
            #pragma unroll
            for (int k = 0; k < 24; ++k) sp[k] = __ldg(pb + (size_t)k * R);
        }
        apply_hop_reg(sp, acc, u, mu, true);
    }

    T out[24];
    if (mode == 0) {
        apply_clover_reg(cl_arr + id, acc, out);
    } else {
        T xd[24], cd[24];
        if (R_TILE == 1) {
            #pragma unroll
            for (int k = 0; k < 24; ++k) xd[k] = __ldg(x_diag + (size_t)k * half_vol + s);
        } else {
            const T *pd = x_diag + (size_t)s * 24 * R + r;
            #pragma unroll
            for (int k = 0; k < 24; ++k) xd[k] = __ldg(pd + (size_t)k * R);
        }
        T sg = (mode == 1) ? (T)-1 : (mode == 4 ? (T)1 : (T)0); // 1: A xd - acc, 2: xd - acc, 3: A (xd - acc), 4: A xd + acc
        #pragma unroll
        for (int k = 0; k < 24; ++k) if (mode == 2 || mode == 3) xd[k] -= acc[k];
        if (mode != 2) apply_clover_reg(cl_arr + id, xd, cd);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = (mode == 2 ? xd[k] : cd[k]) + sg * acc[k];
    }
    if (R_TILE == 1) {
        #pragma unroll
        for (int k = 0; k < 24; ++k) y_out[(size_t)k * half_vol + s] = out[k];
    } else {
        T *po = y_out + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) po[(size_t)k * R] = out[k];
    }
}

template <int R_TILE>
__global__ void pack_scaled_fp16_k(int half_vol, int R, const float *__restrict__ in, __half *__restrict__ out_h, float *__restrict__ scale) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid / R_TILE, r = tid % R_TILE;
    if (s >= half_vol || r >= R) return;
    const float *pi = in + (size_t)s * 24 * R + r;
    float mx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 24; ++k) mx = fmaxf(mx, fabsf(pi[(size_t)k * R]));
    float sc = (mx > 1e-30f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
    float inv = (mx > 1e-30f) ? (32768.0f / mx) : 0.0f;
    scale[(size_t)s * R + r] = sc;
    __half *po = out_h + (size_t)s * 24 * R + r;
    #pragma unroll
    for (int k = 0; k < 24; ++k) po[(size_t)k * R] = __float2half(pi[(size_t)k * R] * inv);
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

template <int R_TILE, typename ClT = Clover32>
__global__ void hop_fused_mrhs_fp16_k(
    int half_vol, int parity_out, int mode,
    const __half *__restrict__ links12_h, const ClT *__restrict__ cl_arr,
    const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const __half *__restrict__ x_in, const float *__restrict__ x_sc,
    const __half *__restrict__ x_diag, const float *__restrict__ xd_sc,
    __half *__restrict__ y_out, float *__restrict__ y_sc,
    const float *__restrict__ x_diag_f32, float *__restrict__ y_out_f32, int R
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
        int nf = __ldg(fwd + id * 4 + mu), nb = __ldg(bwd + id * 4 + mu);
        float sf = (((wrap & 4) || (mu == 0 && (wrap & 8))) ? 0.f : ((mu == 0 && (wrap & 1)) ? 0.5f : -0.5f)) * __ldg(x_sc + (size_t)nf * R + r);
        float sb = (((wrap & 4) || (mu == 0 && (wrap & 16))) ? 0.f : ((mu == 0 && (wrap & 2)) ? 0.5f : -0.5f)) * __ldg(x_sc + (size_t)nb * R + r);
        float u[18], sp[24];
        unpack12_h(links12_h + ((size_t)id * 4 + mu) * 12, false, sf, u);
        const __half *pf = x_in + (size_t)nf * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __half2float(__ldg(pf + (size_t)k * R));
        apply_hop_reg(sp, acc, u, mu, false);
        unpack12_h(links12_h + ((size_t)(base_in + nb) * 4 + mu) * 12, true, sb, u);
        const __half *pb = x_in + (size_t)nb * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) sp[k] = __half2float(__ldg(pb + (size_t)k * R));
        apply_hop_reg(sp, acc, u, mu, true);
    }
    float out[24];
    if (mode == 0) {
        apply_clover_reg(cl_arr + id, acc, out);
    } else if (mode == 2) {
        // mode == 2: y = x_diag_f32 - A_ee^{-1} D_eo x_in  (i.e. I - K or I - K^2 directly!)
        float cd[24];
        apply_clover_reg(cl_arr + id, acc, cd);
        const float *pd = x_diag_f32 + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = __ldg(pd + (size_t)k * R) - cd[k];
    } else if (mode == 3) {
        // mode == 3: y = x_diag_f32 + A_ee^{-1} D_eo x_in  (i.e. (I + K) post-map!)
        float cd[24];
        apply_clover_reg(cl_arr + id, acc, cd);
        const float *pd = x_diag_f32 + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = __ldg(pd + (size_t)k * R) + cd[k];
    } else if (x_diag_f32) {
        float xd[24], cd[24];
        const float *pd = x_diag_f32 + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) xd[k] = __ldg(pd + (size_t)k * R);
        apply_clover_reg(cl_arr + id, xd, cd);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = cd[k] - acc[k];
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
    if (y_out_f32) {
        float *po = y_out_f32 + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) po[(size_t)k * R] = out[k];
    } else {
        float mx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 24; ++k) mx = fmaxf(mx, fabsf(out[k]));
        float sc = (mx > 1e-30f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
        float inv = (mx > 1e-30f) ? (32768.0f / mx) : 0.0f;
        y_sc[(size_t)s * R + r] = sc;
        __half *po = y_out + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) po[(size_t)k * R] = __float2half(out[k] * inv);
    }
}

// 100% COALESCED multi-RHS reduction: consecutive threads hold consecutive `r = threadIdx.x % R_TILE`!
// Computes <a, b> (and optionally <a, a> when `out_n2 != nullptr`) in FP64 with 128-B coalesced GDDR7 loads!
template <int R_TILE>
__global__ void dot_coal_mrhs_k(
    int half_vol, int R, const float *__restrict__ a, const float *__restrict__ b,
    double *__restrict__ out_dot, double *__restrict__ out_n2
) {
    int tid = threadIdx.x;
    int r = (R_TILE == 1) ? 0 : (tid % R_TILE);
    int s_loc = (R_TILE == 1) ? tid : (tid / R_TILE);
    int s_per_blk = (R_TILE == 1) ? blockDim.x : (blockDim.x / R_TILE);
    int s0 = blockIdx.x * s_per_blk + s_loc;
    int stride_s = gridDim.x * s_per_blk;
    double sr = 0.0, si = 0.0, sn = 0.0;
    if (r < R) {
        for (int s = s0; s < half_vol; s += stride_s) {
            if (R_TILE == 1) {
                #pragma unroll
                for (int kc = 0; kc < 12; ++kc) {
                    double ar = (double)a[(size_t)(kc*2) * half_vol + s];
                    double ai = (double)a[(size_t)(kc*2+1) * half_vol + s];
                    if (b) {
                        double br = (double)b[(size_t)(kc*2) * half_vol + s];
                        double bi = (double)b[(size_t)(kc*2+1) * half_vol + s];
                        sr += ar*br + ai*bi; si += ar*bi - ai*br;
                    }
                    if (out_n2) sn += ar*ar + ai*ai;
                }
            } else {
                const float *pa = a + (size_t)s * 24 * R + r;
                const float *pb = b ? (b + (size_t)s * 24 * R + r) : nullptr;
                #pragma unroll
                for (int kc = 0; kc < 12; ++kc) {
                    double ar = (double)pa[(size_t)(kc*2) * R], ai = (double)pa[(size_t)(kc*2+1) * R];
                    if (pb) {
                        double br = (double)pb[(size_t)(kc*2) * R], bi = (double)pb[(size_t)(kc*2+1) * R];
                        sr += ar*br + ai*bi; si += ar*bi - ai*br;
                    }
                    if (out_n2) sn += ar*ar + ai*ai;
                }
            }
        }
    }
    __shared__ double sh_r[256], sh_i[256], sh_n[256];
    sh_r[tid] = sr; sh_i[tid] = si; sh_n[tid] = sn;
    __syncthreads();
    if (R_TILE == 1) {
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (tid < off) { sh_r[tid] += sh_r[tid+off]; sh_i[tid] += sh_i[tid+off]; sh_n[tid] += sh_n[tid+off]; }
            __syncthreads();
        }
        if (tid == 0) {
            if (b) { atomicAdd(&out_dot[0], sh_r[0]); atomicAdd(&out_dot[1], sh_i[0]); }
            if (out_n2) atomicAdd(&out_n2[0], sh_n[0]);
        }
    } else if (tid < R) {
        double tr = 0.0, ti = 0.0, tn = 0.0;
        for (int k = 0; k < s_per_blk; ++k) {
            tr += sh_r[k * R_TILE + tid];
            ti += sh_i[k * R_TILE + tid];
            tn += sh_n[k * R_TILE + tid];
        }
        if (b) { atomicAdd(&out_dot[tid*2], tr); atomicAdd(&out_dot[tid*2 + 1], ti); }
        if (out_n2) atomicAdd(&out_n2[tid], tn);
    }
}

// On-GPU exact in-place f64 residual `r64 = bt64 - r64` and per-RHS `norm2(r64)` (zero __restrict__ aliasing!).
template <int R_TILE>
__global__ void f64_sub_norm_inplace_k(
    int half_vol, int R, const double *__restrict__ bt,
    double *__restrict__ r64, double *__restrict__ out_n2
) {
    int tid = threadIdx.x;
    int r = (R_TILE == 1) ? 0 : (tid % R_TILE);
    int s_loc = (R_TILE == 1) ? tid : (tid / R_TILE);
    int s_per_blk = (R_TILE == 1) ? blockDim.x : (blockDim.x / R_TILE);
    int s0 = blockIdx.x * s_per_blk + s_loc;
    int stride_s = gridDim.x * s_per_blk;
    double sn = 0.0;
    if (r < R) {
        for (int s = s0; s < half_vol; s += stride_s) {
            if (R_TILE == 1) {
                #pragma unroll
                for (int k = 0; k < 24; ++k) {
                    size_t idx = (size_t)k * half_vol + s;
                    double d = bt[idx] - r64[idx];
                    r64[idx] = d; sn += d * d;
                }
            } else {
                size_t base = (size_t)s * 24 * R + r;
                #pragma unroll
                for (int k = 0; k < 24; ++k) {
                    size_t idx = base + (size_t)k * R;
                    double d = bt[idx] - r64[idx];
                    r64[idx] = d; sn += d * d;
                }
            }
        }
    }
    __shared__ double sh[256];
    sh[tid] = sn; __syncthreads();
    if (R_TILE == 1) {
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) { if (tid < off) sh[tid] += sh[tid+off]; __syncthreads(); }
        if (tid == 0) atomicAdd(&out_n2[0], sh[0]);
    } else if (tid < R) {
        double tn = 0.0;
        for (int k = 0; k < s_per_blk; ++k) tn += sh[k * R_TILE + tid];
        atomicAdd(&out_n2[tid], tn);
    }
}

// Apply site-local A_ee^{-1} in FP32 to scale RHS for clover-normalized (I - K) solve: out = A_ee^{-1} * in.
template <typename T, typename ClT, int R_TILE>
__global__ void apply_cl_inv_t_k(int half_vol, int R, const ClT *__restrict__ cl_inv, const T *__restrict__ in, T *__restrict__ out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = (R_TILE == 1) ? tid : (tid / R_TILE);
    int r = (R_TILE == 1) ? 0   : (tid % R_TILE);
    if (s >= half_vol || r >= R) return;
    T x[24], y[24];
    if (R_TILE == 1) {
        #pragma unroll
        for (int k = 0; k < 24; ++k) x[k] = __ldg(in + (size_t)k * half_vol + s);
        apply_clover_reg(cl_inv + s, x, y);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[(size_t)k * half_vol + s] = y[k];
    } else {
        const T *pi = in + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) x[k] = __ldg(pi + (size_t)k * R);
        apply_clover_reg(cl_inv + s, x, y);
        T *po = out + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) po[(size_t)k * R] = y[k];
    }
}

// Accumulates per-RHS ||a - b||^2 (||a||^2 when b == nullptr) into out_n2[r]; same coalesced reduction as above.
template <int R_TILE>
__global__ void f64_norm2_acc_k(int half_vol, int R, const double *__restrict__ a, const double *__restrict__ b, double *__restrict__ out_n2) {
    int tid = threadIdx.x, r = (R_TILE == 1) ? 0 : (tid % R_TILE), s_per_blk = (R_TILE == 1) ? blockDim.x : (blockDim.x / R_TILE);
    size_t ks = (R_TILE == 1) ? (size_t)half_vol : (size_t)R; double sn = 0.0;
    for (int s = blockIdx.x * s_per_blk + ((R_TILE == 1) ? tid : (tid / R_TILE)); r < R && s < half_vol; s += gridDim.x * s_per_blk) {
        size_t base = (R_TILE == 1) ? (size_t)s : ((size_t)s * 24 * R + r);
        #pragma unroll
        for (int k = 0; k < 24; ++k) { double d = a[base + k * ks] - (b ? b[base + k * ks] : 0.0); sn += d * d; }
    }
    __shared__ double sh[256]; sh[tid] = sn; __syncthreads();
    if (R_TILE == 1) { for (int off = blockDim.x >> 1; off > 0; off >>= 1) { if (tid < off) sh[tid] += sh[tid+off]; __syncthreads(); } }
    else if (tid < R) { for (int k = 1; k < s_per_blk; ++k) sh[tid] += sh[k * R_TILE + tid]; }
    if (R_TILE == 1 ? tid == 0 : tid < R) atomicAdd(&out_n2[tid], sh[tid]);
}

__global__ void f64_sub_inplace_k(size_t n, double *__restrict__ a, const double *__restrict__ b) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] -= b[i];
}

// Per-RHS NaN-propagating max(|a|) into out_mx[r] (init 0); monotonic non-negative IEEE-754 u64 order with qNaN > +Inf.
template <int R_TILE>
__global__ void f64_maxabs_k(int half_vol, int R, const double *__restrict__ a, double *__restrict__ out_mx) {
    int tid = threadIdx.x, r = (R_TILE == 1) ? 0 : (tid % R_TILE), spb = (R_TILE == 1) ? blockDim.x : (blockDim.x / R_TILE);
    size_t ks = (R_TILE == 1) ? (size_t)half_vol : (size_t)R; unsigned long long mb = 0ULL;
    for (int s = blockIdx.x * spb + ((R_TILE == 1) ? tid : (tid / R_TILE)); r < R && s < half_vol; s += gridDim.x * spb) {
        size_t base = (R_TILE == 1) ? (size_t)s : ((size_t)s * 24 * R + r);
        #pragma unroll
        for (int k = 0; k < 24; ++k) { double v = a[base + k * ks]; unsigned long long b = isnan(v) ? 0x7ff8000000000000ULL : (unsigned long long)__double_as_longlong(fabs(v)); if (b > mb) mb = b; }
    }
    __shared__ unsigned long long sh[256]; sh[tid] = mb; __syncthreads();
    if (R_TILE == 1) { for (int off = blockDim.x >> 1; off > 0; off >>= 1) { if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off]; __syncthreads(); } }
    else if (tid < R) { for (int k = 1; k < spb; ++k) if (sh[k * R_TILE + tid] > sh[tid]) sh[tid] = sh[k * R_TILE + tid]; }
    if (R_TILE == 1 ? tid == 0 : tid < R) atomicMax((unsigned long long*)(out_mx + tid), sh[tid]);
}
__global__ void f64_scale_rhs_k(int half_vol, int R, int is_soa1, double *__restrict__ x, const double *__restrict__ sc) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, tot = (size_t)half_vol * 24 * R;
    if (tid < tot) { double s = sc[is_soa1 ? 0 : (int)(tid % R)]; if (s != 1.0) x[tid] *= s; }
}
// Computes exact power-of-2 rescale factors for RHS outside [1e-100, 1e100] to prevent FP64 norm^2 underflow/overflow.
// Returns 0 (no rescale), 1 (rescaled), -2 (CUDA err), -3 (NaN/Inf in input).
static int f64_check_rescale_locked(DiracGpuCtx *ctx, int R, int rt, double *a0, double *a1, double rps[32], double rips[32]) {
    int hv = ctx->half_vol, gr = (hv >= 65536) ? 336 : 84, is1 = (rt == 1); unsigned gv = (unsigned)(((size_t)hv * 24 * R + 255) / 256);
    double h_mx[32]; bool need = false; cudaStream_t st = ctx->stream;
    for (int r = 0; r < R; ++r) { rps[r] = 1.0; rips[r] = 1.0; }
    if (cudaMemsetAsync(ctx->ws_n2, 0, R * 8, st)) return -2;
    auto run = [&](auto tag) { constexpr int RT = decltype(tag)::value; f64_maxabs_k<RT><<<gr, 256, 0, st>>>(hv, R, a0, ctx->ws_n2); if (a1) f64_maxabs_k<RT><<<gr, 256, 0, st>>>(hv, R, a1, ctx->ws_n2); };
    if (rt == 1) run(std::integral_constant<int, 1>{}); else if (rt == 8) run(std::integral_constant<int, 8>{}); else if (rt == 16) run(std::integral_constant<int, 16>{}); else run(std::integral_constant<int, 32>{});
    if (cudaGetLastError() || cudaMemcpyAsync(h_mx, ctx->ws_n2, R * 8, cudaMemcpyDeviceToHost, st) || cudaStreamSynchronize(st)) return -2;
    for (int r = 0; r < R; ++r) { if (!std::isfinite(h_mx[r])) return -3;
        if (h_mx[r] > 0.0 && (h_mx[r] < 1e-100 || h_mx[r] > 1e100)) { int ex = ilogb(h_mx[r]); rps[r] = ldexp(1.0, -ex); rips[r] = ldexp(1.0, ex); need = true; } }
    if (!need) return 0;
    if (cudaMemcpyAsync(ctx->ws_sc, rps, R * 8, cudaMemcpyHostToDevice, st)) return -2;
    f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, is1, a0, ctx->ws_sc); if (a1) f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, is1, a1, ctx->ws_sc);
    return cudaGetLastError() ? -2 : 1;
}

__global__ void f64_to_f32_scaled_k(int half_vol, int R, int is_soa1, const double *__restrict__ r64, const double *__restrict__ inv_sc, float *__restrict__ r32, float *__restrict__ r0_32) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)half_vol * 24 * R;
    if (tid >= tot) return;
    int r = is_soa1 ? 0 : (int)(tid % R);
    float v = (float)(r64[tid] * inv_sc[r]);
    r32[tid] = v; r0_32[tid] = v;
}

__global__ void f32_accum_to_f64_k(int half_vol, int R, int is_soa1, const float *__restrict__ dx32, const double *__restrict__ sc, double *__restrict__ xe64) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)half_vol * 24 * R;
    if (tid >= tot) return;
    int r = is_soa1 ? 0 : (int)(tid % R);
    xe64[tid] += sc[r] * (double)dx32[tid];
}

template <int R_TILE>
__global__ void bicg_p_upd_fast_k(
    int half_vol, int R,
    const float *__restrict__ r_v, const float *__restrict__ vv, float *__restrict__ p,
    const double *__restrict__ om_ri, const double *__restrict__ bt_ri, const uint8_t *__restrict__ act
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = (R_TILE == 1) ? tid : (tid / R_TILE);
    int r = (R_TILE == 1) ? 0   : (tid % R_TILE);
    if (s >= half_vol || r >= R) return;
    int active = act[r];
    float omr = (float)om_ri[r*2], omi = (float)om_ri[r*2+1];
    float btr = (float)bt_ri[r*2], bti = (float)bt_ri[r*2+1];
    #pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
        size_t ire = (R_TILE == 1) ? ((size_t)(kc*2)*half_vol + s) : (((size_t)s*24 + kc*2)*R + r);
        size_t iim = (R_TILE == 1) ? ((size_t)(kc*2+1)*half_vol + s) : (ire + R);
        if (!active) { p[ire] = 0.0f; p[iim] = 0.0f; }
        else {
            float pr = p[ire] - (omr * vv[ire] - omi * vv[iim]);
            float pi = p[iim] - (omr * vv[iim] + omi * vv[ire]);
            p[ire] = r_v[ire] + (btr * pr - bti * pi);
            p[iim] = r_v[iim] + (btr * pi + bti * pr);
        }
    }
}

template <int R_TILE>
__global__ void bicg_s_upd_fast_k(
    int half_vol, int R,
    const float *__restrict__ r_v, const float *__restrict__ vv, float *__restrict__ s_v,
    const double *__restrict__ al_ri
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = (R_TILE == 1) ? tid : (tid / R_TILE);
    int r = (R_TILE == 1) ? 0   : (tid % R_TILE);
    if (s >= half_vol || r >= R) return;
    float alr = (float)al_ri[r*2], ali = (float)al_ri[r*2+1];
    #pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
        size_t ire = (R_TILE == 1) ? ((size_t)(kc*2)*half_vol + s) : (((size_t)s*24 + kc*2)*R + r);
        size_t iim = (R_TILE == 1) ? ((size_t)(kc*2+1)*half_vol + s) : (ire + R);
        s_v[ire] = r_v[ire] - (alr * vv[ire] - ali * vv[iim]);
        s_v[iim] = r_v[iim] - (alr * vv[iim] + ali * vv[ire]);
    }
}

// FUSED xr_upd + norm2(r) + <r0, r> in ONE coalesced GDDR7 pass! (Cuts syncs 50% and drops 3 full vector reads!)
template <int R_TILE>
__global__ void bicg_xr_norm_rho_k(
    int half_vol, int R,
    const float *__restrict__ r0_v, const float *__restrict__ p, const float *__restrict__ s_v, const float *__restrict__ t_v,
    float *__restrict__ dx, float *__restrict__ r_v,
    const double *__restrict__ al_ri, const double *__restrict__ om_ri, const uint8_t *__restrict__ act,
    double *__restrict__ out_rho, double *__restrict__ out_n2
) {
    int tid = threadIdx.x;
    int r = (R_TILE == 1) ? 0 : (tid % R_TILE);
    int s_loc = (R_TILE == 1) ? tid : (tid / R_TILE);
    int s_per_blk = (R_TILE == 1) ? blockDim.x : (blockDim.x / R_TILE);
    int s0 = blockIdx.x * s_per_blk + s_loc;
    int stride_s = gridDim.x * s_per_blk;
    double sr = 0.0, si = 0.0, sn = 0.0;
    if (r < R && act[r]) {
        float alr = (float)al_ri[r*2], ali = (float)al_ri[r*2+1];
        float omr = (float)om_ri[r*2], omi = (float)om_ri[r*2+1];
        for (int s = s0; s < half_vol; s += stride_s) {
            #pragma unroll
            for (int kc = 0; kc < 12; ++kc) {
                size_t ire = (R_TILE == 1) ? ((size_t)(kc*2)*half_vol + s) : (((size_t)s*24 + kc*2)*R + r);
                size_t iim = (R_TILE == 1) ? ((size_t)(kc*2+1)*half_vol + s) : (ire + R);
                float pr = p[ire], pi = p[iim], svr = s_v[ire], svi = s_v[iim], tr = t_v[ire], ti = t_v[iim];
                dx[ire] += (alr * pr - ali * pi) + (omr * svr - omi * svi);
                dx[iim] += (alr * pi + ali * pr) + (omr * svi + omi * svr);
                float rr = svr - (omr * tr - omi * ti);
                float ri = svi - (omr * ti + omi * tr);
                r_v[ire] = rr; r_v[iim] = ri;
                double r0r = (double)r0_v[ire], r0i = (double)r0_v[iim];
                double dr = (double)rr, di = (double)ri;
                sr += r0r*dr + r0i*di; si += r0r*di - r0i*dr;
                sn += dr*dr + di*di;
            }
        }
    }
    __shared__ double sh_r[256], sh_i[256], sh_n[256];
    sh_r[tid] = sr; sh_i[tid] = si; sh_n[tid] = sn;
    __syncthreads();
    if (R_TILE == 1) {
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (tid < off) { sh_r[tid] += sh_r[tid+off]; sh_i[tid] += sh_i[tid+off]; sh_n[tid] += sh_n[tid+off]; }
            __syncthreads();
        }
        if (tid == 0) { atomicAdd(&out_rho[0], sh_r[0]); atomicAdd(&out_rho[1], sh_i[0]); atomicAdd(&out_n2[0], sh_n[0]); }
    } else if (tid < R) {
        double tr = 0.0, ti = 0.0, tn = 0.0;
        for (int k = 0; k < s_per_blk; ++k) { tr += sh_r[k*R_TILE + tid]; ti += sh_i[k*R_TILE + tid]; tn += sh_n[k*R_TILE + tid]; }
        atomicAdd(&out_rho[tid*2], tr); atomicAdd(&out_rho[tid*2 + 1], ti); atomicAdd(&out_n2[tid], tn);
    }
}

// D19c distillation. (t, xyz = (x*ly + y)*lz + z) -> parity p and eo index s exactly as Lattice::new (x innermost in (t, z, y) rows; lx even).
__device__ __forceinline__ void distill_site(int lx, int ly, int lz, int t, int xyz, int &p, int &s) {
    int z = xyz % lz, y = (xyz / lz) % ly, x = xyz / (ly * lz); p = (t + x + y + z) & 1; s = (((t * lz + z) * ly + y) * lx + x) >> 1;
}
// RHS j = r0 + j_local is V(t_src)[:, k_src] in spin sp_src on slice t_src (zero elsewhere; caller zeroes be/bo). Layout [site][24][b_cur] or SoA-1 [24][half].
__global__ void distill_build_rhs_k(int lx, int ly, int lz, int t_src, int n_ev, int r0, int b_cur, int is_soa1, int half_vol,
                                    const double *__restrict__ v_src, double *__restrict__ be64, double *__restrict__ bo64) {
    int v3 = lx * ly * lz, tid = blockIdx.x * blockDim.x + threadIdx.x, xyz = tid / b_cur, j = tid % b_cur, p, s;
    if (xyz >= v3) return;
    distill_site(lx, ly, lz, t_src, xyz, p, s);
    int sp = (r0 + j) / n_ev, k = (r0 + j) % n_ev; double *b = p ? bo64 : be64;
    #pragma unroll
    for (int i = 0; i < 6; ++i) { int q = sp * 6 + i; // i = c*2 + ri
        b[is_soa1 ? ((size_t)q * half_vol + s) : (((size_t)s * 24 + q) * b_cur + j)] = __ldg(v_src + ((size_t)k * 3 * v3 + (size_t)xyz * 3) * 2 + i); }
}
// x_slice: col-major (3*v3) x (4*b_cur) C64, column sp*b_cur + j, row xyz*3 + c, gathered from x_e/x_o on slice t_sink.
__global__ void distill_gather_tslice_k(int lx, int ly, int lz, int t_sink, int b_cur, int is_soa1, int half_vol,
                                        const double *__restrict__ xe64, const double *__restrict__ xo64, double *__restrict__ x_slice) {
    int v3 = lx * ly * lz, tid = blockIdx.x * blockDim.x + threadIdx.x, xyz = tid / b_cur, j = tid % b_cur, p, s;
    if (xyz >= v3) return;
    distill_site(lx, ly, lz, t_sink, xyz, p, s);
    const double *x = p ? xo64 : xe64;
    #pragma unroll
    for (int q = 0; q < 24; ++q) // q = (sp*3 + c)*2 + ri
        x_slice[((size_t)((q / 6) * b_cur + j) * 3 * v3 + (size_t)xyz * 3) * 2 + q % 6] = __ldg(x + (is_soa1 ? ((size_t)q * half_vol + s) : (((size_t)s * 24 + q) * b_cur + j)));
}

static void free_ws_locked(DiracGpuCtx *ctx) {
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->stream_xfer) cudaStreamSynchronize(ctx->stream_xfer); if (ctx->ws_ev_h2d) cudaEventDestroy(ctx->ws_ev_h2d); if (ctx->ws_ev_d2h) cudaEventDestroy(ctx->ws_ev_d2h);
    cudaFree(ctx->ws_be64); cudaFree(ctx->ws_bo64); cudaFree(ctx->ws_xo64); cudaFree(ctx->ws_stage64); ctx->ws_be64 = ctx->ws_bo64 = ctx->ws_xo64 = ctx->ws_stage64 = nullptr; ctx->ws_ev_h2d = ctx->ws_ev_d2h = nullptr;
    if (ctx->ws_ev0) cudaEventDestroy(ctx->ws_ev0);
    if (ctx->ws_ev1) cudaEventDestroy(ctx->ws_ev1);
    if (ctx->ws_h_pin) cudaFreeHost(ctx->ws_h_pin);
    cudaFree(ctx->ws_bt64); cudaFree(ctx->ws_xe64); cudaFree(ctx->ws_r64); cudaFree(ctx->ws_pool); cudaFree(ctx->ws_hx); cudaFree(ctx->ws_ht);
    cudaFree(ctx->ws_sx); cudaFree(ctx->ws_st); cudaFree(ctx->ws_red); cudaFree(ctx->ws_n2); cudaFree(ctx->ws_al); cudaFree(ctx->ws_om);
    cudaFree(ctx->ws_bt); cudaFree(ctx->ws_sc); cudaFree(ctx->ws_invsc); cudaFree(ctx->ws_act);
    ctx->ws_bt64 = ctx->ws_xe64 = ctx->ws_r64 = ctx->ws_red = ctx->ws_n2 = ctx->ws_al = ctx->ws_om = ctx->ws_bt = ctx->ws_sc = nullptr;
    ctx->ws_invsc = ctx->ws_h_pin = nullptr; ctx->ws_pool = ctx->ws_sx = ctx->ws_st = nullptr; ctx->ws_hx = ctx->ws_ht = nullptr;
    ctx->ws_act = nullptr; ctx->ws_ev0 = ctx->ws_ev1 = nullptr; ctx->ws_R = 0; ctx->ws_fp16 = false;
}

static cudaError_t ensure_ws_locked(DiracGpuCtx *ctx, int R, bool need_fp16) {
    if (ctx->ws_R >= R && (!need_fp16 || ctx->ws_fp16)) return cudaSuccess;
    free_ws_locked(ctx);
    size_t nf = (size_t)ctx->half_vol * 24 * R, nsc = (size_t)ctx->half_vol * R;
    cudaError_t e = cudaSuccess;
    if ((e = cudaMalloc(&ctx->ws_bt64, nf*8)) || (e = cudaMalloc(&ctx->ws_xe64, nf*8)) || (e = cudaMalloc(&ctx->ws_r64, nf*8))
        || (e = cudaMalloc(&ctx->ws_pool, nf * 8 * sizeof(float))) || (need_fp16 && ((e = cudaMalloc(&ctx->ws_hx, nf*2))
        || (e = cudaMalloc(&ctx->ws_ht, nf*2)) || (e = cudaMalloc(&ctx->ws_sx, nsc*4)) || (e = cudaMalloc(&ctx->ws_st, nsc*4))))
        || (e = cudaMalloc(&ctx->ws_red, 64*8)) || (e = cudaMalloc(&ctx->ws_n2, 32*8)) || (e = cudaMalloc(&ctx->ws_al, 64*8))
        || (e = cudaMalloc(&ctx->ws_om, 64*8)) || (e = cudaMalloc(&ctx->ws_bt, 64*8)) || (e = cudaMalloc(&ctx->ws_sc, 32*8))
        || (e = cudaMalloc(&ctx->ws_invsc, 32*8)) || (e = cudaMalloc(&ctx->ws_act, 32)) || (e = cudaEventCreate(&ctx->ws_ev0))
        || (e = cudaEventCreate(&ctx->ws_ev1)) || (e = cudaHostAlloc((void**)&ctx->ws_h_pin, nf*8, cudaHostAllocDefault))) {
        free_ws_locked(ctx); return e;
    }
    ctx->ws_R = R; ctx->ws_fp16 = need_fp16;
    return cudaSuccess;
}

static cudaError_t ensure_full_ws_locked(DiracGpuCtx *ctx, int R, bool need_fp16, bool need_stage) {
    cudaError_t e = ensure_ws_locked(ctx, R, need_fp16); size_t nb = (size_t)ctx->half_vol * 24 * ctx->ws_R * 8;
    if (e || (!ctx->ws_be64 && (e = cudaMalloc(&ctx->ws_be64, nb))) || (!ctx->ws_bo64 && (e = cudaMalloc(&ctx->ws_bo64, nb))) || (!ctx->ws_xo64 && (e = cudaMalloc(&ctx->ws_xo64, nb)))
        || (!ctx->ws_ev_h2d && (e = cudaEventCreateWithFlags(&ctx->ws_ev_h2d, cudaEventDisableTiming))) || (!ctx->ws_ev_d2h && (e = cudaEventCreateWithFlags(&ctx->ws_ev_d2h, cudaEventDisableTiming)))
        || (need_stage && !ctx->ws_stage64 && (e = cudaMalloc(&ctx->ws_stage64, 2 * nb)))) free_ws_locked(ctx);
    return e; // full-solve buffers sized for ws_R like the rest of ws; any failure frees the whole workspace
}

extern "C" {

void dirac_gpu_destroy(DiracGpuCtx *ctx) {
    if (!ctx) return;
    free_ws_locked(ctx); // unlocked by design: the caller owns ctx exclusively at destroy
    cudaFree(ctx->d_links12); cudaFree(ctx->d_links12_64); cudaFree(ctx->d_links12_h);
    cudaFree(ctx->d_cl); cudaFree(ctx->d_cl_inv); cudaFree(ctx->d_cl_inv_h); cudaFree(ctx->d_cl64); cudaFree(ctx->d_cl64_inv);
    cudaFree(ctx->d_fwd); cudaFree(ctx->d_bwd); cudaFree(ctx->d_twrap);
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    if (ctx->stream_xfer) cudaStreamDestroy(ctx->stream_xfer);
    delete ctx;
}

void dirac_gpu_release_workspace(DiracGpuCtx *ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->mtx);
    free_ws_locked(ctx);
}

DiracGpuCtx* dirac_gpu_create(
    int lt, int lx, int ly, int lz,
    const float *links12_f32, const Clover32 *cl_f32, const Clover32 *cl_inv_f32,
    const double *links12_f64, const Clover64 *cl_f64, const Clover64 *cl_inv_f64,
    const int *fwd, const int *bwd, const uint8_t *twrap
) {
    if (lt < 2 || lx < 2 || ly < 2 || lz < 2 || (lt & 1) || (lx & 1) || (ly & 1) || (lz & 1)) return nullptr;
    if (!links12_f32 || !cl_f32 || !cl_inv_f32 || !links12_f64 || !cl_f64 || !cl_inv_f64 || !fwd || !bwd || !twrap) return nullptr;
    size_t v_sz = (size_t)lt * (size_t)lx * (size_t)ly * (size_t)lz;
    if (v_sz == 0 || v_sz > 16000000ULL) return nullptr;

    DiracGpuCtx *ctx = new DiracGpuCtx{};
    ctx->lt = lt; ctx->lx = lx; ctx->ly = ly; ctx->lz = lz;
    ctx->vol = (int)v_sz; ctx->half_vol = (int)(v_sz / 2);
    size_t l_n = v_sz * 4 * 12;
    CK_FAIL(cudaStreamCreate(&ctx->stream));
    CK_FAIL(cudaStreamCreateWithFlags(&ctx->stream_xfer, cudaStreamNonBlocking));
    CK_FAIL(cudaMalloc(&ctx->d_links12, l_n * sizeof(float)));
    CK_FAIL(cudaMalloc(&ctx->d_links12_64, l_n * sizeof(double)));
    CK_FAIL(cudaMalloc(&ctx->d_links12_h, l_n * sizeof(__half)));
    CK_FAIL(cudaMalloc(&ctx->d_cl, v_sz * sizeof(Clover32)));
    CK_FAIL(cudaMalloc(&ctx->d_cl_inv, v_sz * sizeof(Clover32)));
    CK_FAIL(cudaMalloc(&ctx->d_cl_inv_h, v_sz * sizeof(Clover16)));
    CK_FAIL(cudaMalloc(&ctx->d_cl64, v_sz * sizeof(Clover64)));
    CK_FAIL(cudaMalloc(&ctx->d_cl64_inv, v_sz * sizeof(Clover64)));
    CK_FAIL(cudaMalloc(&ctx->d_fwd, v_sz * 4 * sizeof(int)));
    CK_FAIL(cudaMalloc(&ctx->d_bwd, v_sz * 4 * sizeof(int)));
    CK_FAIL(cudaMalloc(&ctx->d_twrap, v_sz * sizeof(uint8_t)));
    CK_FAIL(cudaMemcpyAsync(ctx->d_links12, links12_f32, l_n * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_links12_64, links12_f64, l_n * sizeof(double), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_cl, cl_f32, v_sz * sizeof(Clover32), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_cl_inv, cl_inv_f32, v_sz * sizeof(Clover32), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_cl64, cl_f64, v_sz * sizeof(Clover64), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_cl64_inv, cl_inv_f64, v_sz * sizeof(Clover64), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_fwd, fwd, v_sz * 4 * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_bwd, bwd, v_sz * 4 * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    CK_FAIL(cudaMemcpyAsync(ctx->d_twrap, twrap, v_sz * sizeof(uint8_t), cudaMemcpyHostToDevice, ctx->stream));
    f32_to_f16_arr<<<(l_n + 255) / 256, 256, 0, ctx->stream>>>(ctx->d_links12, ctx->d_links12_h, l_n);
    pack_cl16_k<<<(ctx->vol + 255) / 256, 256, 0, ctx->stream>>>(ctx->d_cl_inv, ctx->d_cl_inv_h, ctx->vol);
    CK_FAIL(cudaGetLastError());
    CK_FAIL(cudaStreamSynchronize(ctx->stream));
    return ctx;
fail:
    dirac_gpu_destroy(ctx);
    return nullptr;
}

int dirac_gpu_bench_schur(
    DiracGpuCtx *ctx, int R, int prec_mode, int iters,
    const float *h_x, float *h_y, double *out_ms_per_op
) {
    if (!ctx || !h_x || R < 1 || R > 32 || iters <= 0 || prec_mode < 0 || prec_mode > 2 || (prec_mode == 2 && R != 1)) return -1;
    std::lock_guard<std::mutex> lk(ctx->mtx);
    int rc = 0;
    size_t n_f = (size_t)ctx->half_vol * 24 * R;
    float *d_x = nullptr, *d_y = nullptr, *d_t = nullptr;
    __half *hx = nullptr, *ht = nullptr, *hy = nullptr;
    float *sx = nullptr, *st = nullptr, *sy = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    int blk = 128;
    float ms = 0.0f;

    CK_CLEAN(cudaMalloc(&d_x, n_f * 4));
    CK_CLEAN(cudaMalloc(&d_y, n_f * 4));
    CK_CLEAN(cudaMalloc(&d_t, n_f * 4));
    CK_CLEAN(cudaMemcpyAsync(d_x, h_x, n_f * 4, cudaMemcpyHostToDevice, ctx->stream));
    CK_CLEAN(cudaEventCreate(&ev0));
    CK_CLEAN(cudaEventCreate(&ev1));

    if (prec_mode == 2) {
        int grd = (ctx->half_vol + blk - 1) / blk;
        auto run1 = [&]() {
            hop_fused_mrhs_k<float, Clover32, 1><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, 1);
            hop_fused_mrhs_k<float, Clover32, 1><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, 1);
        };
        for (int i = 0; i < 3; ++i) run1();
        CK_CLEAN(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) run1();
        CK_CLEAN(cudaEventRecord(ev1, ctx->stream));
    } else if (prec_mode == 0) {
        int rtile = (R <= 8) ? 8 : (R <= 16 ? 16 : 32);
        int grd = (int)(((size_t)ctx->half_vol * rtile + blk - 1) / blk);
        auto launch = [&]() {
            if (rtile == 8) {
                hop_fused_mrhs_k<float, Clover32, 8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, R);
                hop_fused_mrhs_k<float, Clover32, 8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, R);
            } else if (rtile == 16) {
                hop_fused_mrhs_k<float, Clover32, 16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, R);
                hop_fused_mrhs_k<float, Clover32, 16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, R);
            } else {
                hop_fused_mrhs_k<float, Clover32, 32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, R);
                hop_fused_mrhs_k<float, Clover32, 32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, R);
            }
        };
        for (int i = 0; i < 3; ++i) launch();
        CK_CLEAN(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) launch();
        CK_CLEAN(cudaEventRecord(ev1, ctx->stream));
    } else {
        int rtile = (R <= 8) ? 8 : (R <= 16 ? 16 : 32);
        size_t n_sc = (size_t)ctx->half_vol * R;
        CK_CLEAN(cudaMalloc(&hx, n_f*2)); CK_CLEAN(cudaMalloc(&ht, n_f*2)); CK_CLEAN(cudaMalloc(&hy, n_f*2));
        CK_CLEAN(cudaMalloc(&sx, n_sc*4)); CK_CLEAN(cudaMalloc(&st, n_sc*4)); CK_CLEAN(cudaMalloc(&sy, n_sc*4));
        int grd = (int)(((size_t)ctx->half_vol * rtile + blk - 1) / blk);
        if (rtile == 8) pack_scaled_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        else if (rtile == 16) pack_scaled_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        else pack_scaled_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        auto launch16 = [&]() {
            if (rtile == 8) {
                hop_fused_mrhs_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, nullptr, nullptr, R);
            } else if (rtile == 16) {
                hop_fused_mrhs_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, nullptr, nullptr, R);
            } else {
                hop_fused_mrhs_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, nullptr, nullptr, R);
            }
        };
        for (int i = 0; i < 3; ++i) launch16();
        CK_CLEAN(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) launch16();
        CK_CLEAN(cudaEventRecord(ev1, ctx->stream));
        if (h_y) {
            if (rtile == 8) unpack_scaled_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, hy, sy, d_y);
            else if (rtile == 16) unpack_scaled_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, hy, sy, d_y);
            else unpack_scaled_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, hy, sy, d_y);
        }
    }
    CK_CLEAN(cudaGetLastError());
    CK_CLEAN(cudaEventSynchronize(ev1));
    CK_CLEAN(cudaEventElapsedTime(&ms, ev0, ev1));
    if (out_ms_per_op) *out_ms_per_op = (double)ms / (double)iters;
    if (h_y) CK_CLEAN(cudaMemcpyAsync(h_y, d_y, n_f * 4, cudaMemcpyDeviceToHost, ctx->stream));
    CK_CLEAN(cudaStreamSynchronize(ctx->stream));

cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    cudaFree(hx); cudaFree(ht); cudaFree(hy); cudaFree(sx); cudaFree(st); cudaFree(sy);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    return rc;
}

static int solve_schur_dev_locked(DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, int *out_matvecs, int *out_restarts, double *out_gpu_ms);

// 100% ON-GPU Mixed-Precision Even-Odd Solver (outer f64 defect correction + inner f32 / scaled-f16 BiCGStab).
// Zero PCIe transfers between restarts! Automatically falls back from scaled-FP16 -> FP32 on stagnation.
// Returns: 0 = all RHS converged to <= tol; 1 = did not converge within budget; -1 = invalid args; -2 = CUDA error; -3 = NaN/Inf.
int dirac_gpu_solve_schur_f64(
    DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters,
    const double *h_bt64, double *h_xe64, int *out_matvecs, int *out_restarts, double *out_gpu_ms
) {
    if (!ctx || !h_bt64 || !h_xe64 || R < 1 || R > 32 || prec_mode < 0 || prec_mode > 4
        || (prec_mode == 2 && R != 1) || !std::isfinite(tol) || tol < 0.0 || max_iters < 0) {
        return -1;
    }
    int rc = 0;
    size_t nf = (size_t)ctx->half_vol * 24 * R;
    std::lock_guard<std::mutex> lk(ctx->mtx);
    CK_CLEAN(ensure_ws_locked(ctx, R, prec_mode == 1 || prec_mode == 3 || prec_mode == 4));
    CK_CLEAN(cudaStreamSynchronize(ctx->stream)); // pinned staging may still feed an aborted earlier call
    memcpy(ctx->ws_h_pin, h_bt64, nf*8);
    CK_CLEAN(cudaMemcpyAsync(ctx->ws_bt64, ctx->ws_h_pin, nf*8, cudaMemcpyHostToDevice, ctx->stream));
    rc = solve_schur_dev_locked(ctx, R, prec_mode, tol, max_iters, out_matvecs, out_restarts, out_gpu_ms);
    if (rc == 0 || rc == 1 || rc == -3) {
        CK_CLEAN(cudaMemcpyAsync(ctx->ws_h_pin, ctx->ws_xe64, nf*8, cudaMemcpyDeviceToHost, ctx->stream)); CK_CLEAN(cudaStreamSynchronize(ctx->stream));
        memcpy(h_xe64, ctx->ws_h_pin, nf*8);
    }
cleanup:
    return rc;
}

// Device core ws_bt64 -> ws_xe64. Caller holds ctx->mtx, ran ensure_ws_locked, queued ws_bt64; ws stays allocated.
static int solve_schur_dev_locked(DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, int *out_matvecs, int *out_restarts, double *out_gpu_ms) {
    if (!ctx->ws_bt64 || ctx->ws_R < R || ((prec_mode == 1 || prec_mode == 3 || prec_mode == 4) && !ctx->ws_fp16)) return -1;
    int rc = 0;
    int is_soa1 = (prec_mode == 2) ? 1 : 0;
    int rtile = is_soa1 ? 1 : ((R <= 8) ? 8 : (R <= 16 ? 16 : 32));
    size_t nf = (size_t)ctx->half_vol * 24 * R;

    double *d_bt64 = nullptr, *d_xe64 = nullptr, *d_r64 = nullptr;
    float *d_pool = nullptr;
    __half *d_hx = nullptr, *d_ht = nullptr; float *d_sx = nullptr, *d_st = nullptr;
    double *d_red = nullptr, *d_n2 = nullptr, *d_al = nullptr, *d_om = nullptr, *d_bt = nullptr, *d_sc = nullptr, *d_invsc = nullptr;
    uint8_t *d_act = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    float *d_p = nullptr, *d_v = nullptr, *d_r = nullptr, *d_r0 = nullptr;
    float *d_s = nullptr, *d_t = nullptr, *d_dx = nullptr, *d_to = nullptr;
    double *d_to64 = nullptr;
    int blk = 128;
    int grd_op = (int)(((size_t)ctx->half_vol * rtile + blk - 1) / blk);
    int grd_vec24 = (int)(((size_t)ctx->half_vol * 24 * R + 255) / 256);
    int grd_red = (ctx->half_vol >= 65536) ? 336 : 84;
    int cur_prec = prec_mode;
    int matvecs = 0, restarts = 0;
    double prev_max_rel = 1e9;
    double bn[32] = {0}, rn2[32] = {0}, sc[32] = {0}, inv_sc[32] = {0};
    double rho[64] = {0}, al[64] = {0}, om[64] = {0}, bt[64] = {0}, h_red[64] = {0}, h_red2[64] = {0}, h_n2[32] = {0};
    uint8_t act[32] = {0};
    bool has_nan = false, converged = false, updated = false;
    float ms = 0.0f;

    d_bt64 = ctx->ws_bt64; d_xe64 = ctx->ws_xe64; d_r64 = ctx->ws_r64; d_pool = ctx->ws_pool; ev0 = ctx->ws_ev0; ev1 = ctx->ws_ev1;
    d_p = d_pool; d_v = d_pool + nf; d_r = d_pool + 2*nf; d_r0 = d_pool + 3*nf;
    d_s = d_pool + 4*nf; d_t = d_pool + 5*nf; d_dx = d_pool + 6*nf; d_to = d_pool + 7*nf;
    d_to64 = (double*)d_pool; // Aliases d_p + d_v (never live during outer f64 check!)

    d_hx = ctx->ws_hx; d_ht = ctx->ws_ht; d_sx = ctx->ws_sx; d_st = ctx->ws_st; d_act = ctx->ws_act; d_red = ctx->ws_red;
    d_n2 = ctx->ws_n2; d_al = ctx->ws_al; d_om = ctx->ws_om; d_bt = ctx->ws_bt; d_sc = ctx->ws_sc; d_invsc = ctx->ws_invsc;

    CK_CLEAN(cudaMemsetAsync(d_xe64, 0, nf*8, ctx->stream));
    CK_CLEAN(cudaMemsetAsync(d_r64, 0, nf*8, ctx->stream));

    {
    auto launch_f64 = [&]() -> cudaError_t {
        if (rtile == 1) {
            hop_fused_mrhs_k<double, Clover64, 1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_64, ctx->d_cl64_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_xe64, nullptr, d_to64, 1);
            hop_fused_mrhs_k<double, Clover64, 1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_64, ctx->d_cl64, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to64, d_xe64, d_r64, 1);
        } else if (rtile == 8) {
            hop_fused_mrhs_k<double, Clover64, 8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_64, ctx->d_cl64_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_xe64, nullptr, d_to64, R);
            hop_fused_mrhs_k<double, Clover64, 8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_64, ctx->d_cl64, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to64, d_xe64, d_r64, R);
        } else if (rtile == 16) {
            hop_fused_mrhs_k<double, Clover64, 16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_64, ctx->d_cl64_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_xe64, nullptr, d_to64, R);
            hop_fused_mrhs_k<double, Clover64, 16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_64, ctx->d_cl64, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to64, d_xe64, d_r64, R);
        } else {
            hop_fused_mrhs_k<double, Clover64, 32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_64, ctx->d_cl64_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_xe64, nullptr, d_to64, R);
            hop_fused_mrhs_k<double, Clover64, 32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_64, ctx->d_cl64, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to64, d_xe64, d_r64, R);
        }
        return cudaGetLastError();
    };
    auto launch_sub_n2 = [&](double *h_out_n2) -> cudaError_t {
        cudaError_t e = cudaMemsetAsync(d_n2, 0, R * 8, ctx->stream);
        if (e != cudaSuccess) return e;
        if (rtile == 1) f64_sub_norm_inplace_k<1><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, 1, d_bt64, d_r64, d_n2);
        else if (rtile == 8) f64_sub_norm_inplace_k<8><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_bt64, d_r64, d_n2);
        else if (rtile == 16) f64_sub_norm_inplace_k<16><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_bt64, d_r64, d_n2);
        else f64_sub_norm_inplace_k<32><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_bt64, d_r64, d_n2);
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(h_out_n2, d_n2, R * 8, cudaMemcpyDeviceToHost, ctx->stream); if (e != cudaSuccess) return e;
        return cudaStreamSynchronize(ctx->stream);
    };
    auto dot_coal = [&](const float *a, const float *b, double *h_dot, double *h_n2) -> cudaError_t {
        cudaError_t e = cudaSuccess;
        if (h_dot) { e = cudaMemsetAsync(d_red, 0, R * 16, ctx->stream); if (e != cudaSuccess) return e; }
        if (h_n2)  { e = cudaMemsetAsync(d_n2, 0, R * 8, ctx->stream); if (e != cudaSuccess) return e; }
        double *pd = h_dot ? d_red : nullptr, *pn = h_n2 ? d_n2 : nullptr;
        if (rtile == 1) dot_coal_mrhs_k<1><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, 1, a, b, pd, pn);
        else if (rtile == 8) dot_coal_mrhs_k<8><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, a, b, pd, pn);
        else if (rtile == 16) dot_coal_mrhs_k<16><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, a, b, pd, pn);
        else dot_coal_mrhs_k<32><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, a, b, pd, pn);
        e = cudaGetLastError(); if (e != cudaSuccess) return e;
        if (h_dot) { e = cudaMemcpyAsync(h_dot, d_red, R * 16, cudaMemcpyDeviceToHost, ctx->stream); if (e != cudaSuccess) return e; }
        if (h_n2)  { e = cudaMemcpyAsync(h_n2, d_n2, R * 8, cudaMemcpyDeviceToHost, ctx->stream); if (e != cudaSuccess) return e; }
        return cudaStreamSynchronize(ctx->stream);
    };

    auto apply_inner = [&](const float *xin, float *yout) {
        if (rtile == 1) {
            hop_fused_mrhs_k<float, Clover32, 1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, 1);
            hop_fused_mrhs_k<float, Clover32, 1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, 1);
        } else if (cur_prec == 0) {
            if (rtile == 8) {
                hop_fused_mrhs_k<float, Clover32, 8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, R);
                hop_fused_mrhs_k<float, Clover32, 8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, R);
            } else if (rtile == 16) {
                hop_fused_mrhs_k<float, Clover32, 16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, R);
                hop_fused_mrhs_k<float, Clover32, 16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, R);
            } else {
                hop_fused_mrhs_k<float, Clover32, 32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, nullptr, d_to, R);
                hop_fused_mrhs_k<float, Clover32, 32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_to, xin, yout, R);
            }
        } else if (cur_prec == 3 || cur_prec == 4) {
            int steps = (cur_prec == 4) ? 8 : 2;
            auto run_poly = [&](auto tag) {
                constexpr int RT = decltype(tag)::value;
                pack_scaled_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                for (int k = 0; k < steps - 1; ++k) {
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, d_hx, d_sx, nullptr, nullptr, R);
                }
                hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 2, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            };
            if (rtile == 8) run_poly(std::integral_constant<int, 8>{});
            else if (rtile == 16) run_poly(std::integral_constant<int, 16>{});
            else run_poly(std::integral_constant<int, 32>{});
        } else {
            if (rtile == 8) {
                pack_scaled_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            } else if (rtile == 16) {
                pack_scaled_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            } else {
                pack_scaled_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            }
        }
    };

    auto cdiv_d = [](double ar, double ai, double br, double bi, double &or_, double &oi) {
        double d = br*br + bi*bi;
        if (d < 1e-60) { or_ = 0; oi = 0; } else { or_ = (ar*br + ai*bi)/d; oi = (ai*br - ar*bi)/d; }
    };
    auto cmul_d = [](double ar, double ai, double br, double bi, double &or_, double &oi) {
        or_ = ar*br - ai*bi; oi = ar*bi + ai*br;
    };

    CK_CLEAN(cudaEventRecord(ev0, ctx->stream));

    CK_CLEAN(launch_sub_n2(rn2)); // d_r64 == 0 -> computes norm2(bt64) and r64 = bt64!
    double rps[32], rips[32]; int rsc = 0;
    for (int r = 0; r < R; ++r) if (rn2[r] == 0.0 || !std::isfinite(rn2[r])) { rsc = f64_check_rescale_locked(ctx, R, rtile, d_bt64, nullptr, rps, rips); break; }
    if (rsc == -2) { rc = -2; goto cleanup; } else if (rsc == -3) has_nan = true;
    else if (rsc == 1) { CK_CLEAN(cudaMemsetAsync(d_r64, 0, nf * 8, ctx->stream)); CK_CLEAN(launch_sub_n2(rn2)); }
    for (int r = 0; r < R; ++r) {
        if (!std::isfinite(rn2[r])) { has_nan = true; break; }
        bn[r] = sqrt(rn2[r]);
    }

    while (!has_nan && matvecs < max_iters && restarts < 14) {
        restarts++;
        if (restarts > 1) { CK_CLEAN(launch_f64()); CK_CLEAN(launch_sub_n2(rn2)); }
        double max_rel = 0.0;
        int any_need = 0;
        for (int r = 0; r < R; ++r) {
            if (!std::isfinite(rn2[r])) { has_nan = true; break; }
            double rn = sqrt(rn2[r]);
            double rel = (bn[r] > 0.0) ? (rn / bn[r]) : (rn > 0.0 ? INFINITY : 0.0);
            if (!std::isfinite(rel)) { has_nan = true; break; }
            if (rel > tol * 0.4) { sc[r] = rn; inv_sc[r] = 1.0 / rn; act[r] = 1; any_need = 1; if (rel > max_rel) max_rel = rel; }
            else { sc[r] = 0.0; inv_sc[r] = 0.0; act[r] = 0; }
        }
        if (has_nan) break;
        if (!any_need) { converged = true; break; }
        if ((cur_prec == 1 || cur_prec == 3 || cur_prec == 4) && restarts > 2 && max_rel > 0.5 * prev_max_rel) cur_prec = 0;
        prev_max_rel = max_rel;

        CK_CLEAN(cudaMemcpyAsync(d_invsc, inv_sc, R*8, cudaMemcpyHostToDevice, ctx->stream));
        CK_CLEAN(cudaMemcpyAsync(d_sc, sc, R*8, cudaMemcpyHostToDevice, ctx->stream));
        f64_to_f32_scaled_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_r64, d_invsc, d_r, d_r0);
        if (cur_prec == 3 || cur_prec == 4) {
            if (rtile == 8) apply_cl_inv_t_k<float, Clover32, 8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, ctx->d_cl_inv, d_r0, d_r);
            else if (rtile == 16) apply_cl_inv_t_k<float, Clover32, 16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, ctx->d_cl_inv, d_r0, d_r);
            else apply_cl_inv_t_k<float, Clover32, 32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, ctx->d_cl_inv, d_r0, d_r);
            CK_CLEAN(cudaMemcpyAsync(d_r0, d_r, nf*4, cudaMemcpyDeviceToDevice, ctx->stream));
        }
        CK_CLEAN(cudaMemsetAsync(d_p, 0, nf*4, ctx->stream));
        CK_CLEAN(cudaMemsetAsync(d_v, 0, nf*4, ctx->stream));
        CK_CLEAN(cudaMemsetAsync(d_dx, 0, nf*4, ctx->stream));
        for (int r = 0; r < R; ++r) { rho[r*2]=1; rho[r*2+1]=0; al[r*2]=1; al[r*2+1]=0; om[r*2]=1; om[r*2+1]=0; }

        double inner_tol = fmax(tol * 0.25 / max_rel, (cur_prec == 1 || cur_prec == 3 || cur_prec == 4) ? 5e-4 : 3e-6);
        int lim_mv = matvecs + ((max_iters - matvecs < 260) ? (max_iters - matvecs) : 260);
        if (cur_prec == 3 || cur_prec == 4) {
            CK_CLEAN(dot_coal(d_r0, d_r, h_red, h_n2));
            double r0n = 0.0; for (int r = 0; r < R; ++r) r0n = fmax(r0n, sqrt(h_n2[r]));
            inner_tol *= fmax(r0n, 1e-12);
        } else {
            for (int r = 0; r < R; ++r) { h_red[r*2] = act[r] ? 1.0 : 0.0; h_red[r*2+1] = 0.0; }
        }
        while (matvecs < lim_mv) {
            int any_act = 0;
            for (int r = 0; r < R; ++r) {
                if (!act[r] || hypot(h_red[r*2], h_red[r*2+1]) < 1e-30 || !std::isfinite(h_red[r*2]) || !std::isfinite(h_red[r*2+1])) { act[r]=0; bt[r*2]=0; bt[r*2+1]=0; continue; }
                double q1r, q1i, q2r, q2i;
                cdiv_d(h_red[r*2], h_red[r*2+1], rho[r*2], rho[r*2+1], q1r, q1i);
                cdiv_d(al[r*2], al[r*2+1], om[r*2], om[r*2+1], q2r, q2i);
                cmul_d(q1r, q1i, q2r, q2i, bt[r*2], bt[r*2+1]);
                any_act = 1;
            }
            if (!any_act) break;
            CK_CLEAN(cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream));
            CK_CLEAN(cudaMemcpyAsync(d_bt, bt, R*16, cudaMemcpyHostToDevice, ctx->stream));
            CK_CLEAN(cudaMemcpyAsync(d_act, act, R, cudaMemcpyHostToDevice, ctx->stream));
            if (rtile == 1) bicg_p_upd_fast_k<1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, d_r, d_v, d_p, d_om, d_bt, d_act);
            else if (rtile == 8) bicg_p_upd_fast_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_p, d_om, d_bt, d_act);
            else if (rtile == 16) bicg_p_upd_fast_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_p, d_om, d_bt, d_act);
            else bicg_p_upd_fast_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_p, d_om, d_bt, d_act);
            apply_inner(d_p, d_v); matvecs++;
            CK_CLEAN(dot_coal(d_r0, d_v, h_red2, nullptr));
            for (int r = 0; r < R; ++r) {
                if (!act[r] || hypot(h_red2[r*2], h_red2[r*2+1]) < 1e-30 || !std::isfinite(h_red2[r*2])) { act[r]=0; al[r*2]=0; al[r*2+1]=0; }
                else cdiv_d(h_red[r*2], h_red[r*2+1], h_red2[r*2], h_red2[r*2+1], al[r*2], al[r*2+1]);
            }
            CK_CLEAN(cudaMemcpyAsync(d_al, al, R*16, cudaMemcpyHostToDevice, ctx->stream));
            if (rtile == 1) bicg_s_upd_fast_k<1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, d_r, d_v, d_s, d_al);
            else if (rtile == 8) bicg_s_upd_fast_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_s, d_al);
            else if (rtile == 16) bicg_s_upd_fast_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_s, d_al);
            else bicg_s_upd_fast_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_s, d_al);
            apply_inner(d_s, d_t); matvecs++;
            CK_CLEAN(dot_coal(d_t, d_s, h_red2, h_n2));
            for (int r = 0; r < R; ++r) {
                if (!act[r] || h_n2[r] < 1e-30 || !std::isfinite(h_n2[r])) { om[r*2]=0; om[r*2+1]=0; }
                else { om[r*2] = h_red2[r*2]/h_n2[r]; om[r*2+1] = h_red2[r*2+1]/h_n2[r]; }
            }
            CK_CLEAN(cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream));
            CK_CLEAN(cudaMemcpyAsync(d_act, act, R, cudaMemcpyHostToDevice, ctx->stream));
            CK_CLEAN(cudaMemsetAsync(d_red, 0, R * 16, ctx->stream));
            CK_CLEAN(cudaMemsetAsync(d_n2, 0, R * 8, ctx->stream));
            if (rtile == 1) bicg_xr_norm_rho_k<1><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, 1, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            else if (rtile == 8) bicg_xr_norm_rho_k<8><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            else if (rtile == 16) bicg_xr_norm_rho_k<16><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            else bicg_xr_norm_rho_k<32><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            CK_CLEAN(cudaGetLastError());
            for (int r = 0; r < R; ++r) { rho[r*2] = h_red[r*2]; rho[r*2+1] = h_red[r*2+1]; }
            CK_CLEAN(cudaMemcpyAsync(h_red, d_red, R * 16, cudaMemcpyDeviceToHost, ctx->stream));
            CK_CLEAN(cudaMemcpyAsync(h_n2, d_n2, R * 8, cudaMemcpyDeviceToHost, ctx->stream));
            CK_CLEAN(cudaStreamSynchronize(ctx->stream));
            int rem = 0;
            for (int r = 0; r < R; ++r) {
                if (!act[r]) continue;
                if (!std::isfinite(h_n2[r]) || sqrt(h_n2[r]) <= inner_tol || hypot(om[r*2], om[r*2+1]) < 1e-30) act[r] = 0;
                else rem = 1;
            }
            if (!rem) break;
        }
        if (cur_prec == 3 || cur_prec == 4) {
            int deg = (cur_prec == 4) ? 7 : 1;
            auto post_poly = [&](auto tag) {
                constexpr int RT = decltype(tag)::value;
                cudaMemcpyAsync(d_to, d_dx, nf*4, cudaMemcpyDeviceToDevice, ctx->stream);
                for (int k = 0; k < deg; ++k) {
                    pack_scaled_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_to, d_hx, d_sx);
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 3, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, d_dx, d_to, R);
                }
            };
            if (rtile == 8) post_poly(std::integral_constant<int, 8>{});
            else if (rtile == 16) post_poly(std::integral_constant<int, 16>{});
            else post_poly(std::integral_constant<int, 32>{});
            f32_accum_to_f64_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_to, d_sc, d_xe64);
        } else {
            f32_accum_to_f64_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_dx, d_sc, d_xe64);
        }
        CK_CLEAN(cudaGetLastError());
        updated = true;
    }

    if (!has_nan && !converged) {
        if (updated) { CK_CLEAN(launch_f64()); CK_CLEAN(launch_sub_n2(rn2)); }
        converged = true;
        for (int r = 0; r < R; ++r) {
            if (!std::isfinite(rn2[r])) { has_nan = true; converged = false; break; }
            double rn = sqrt(rn2[r]);
            if (bn[r] > 0.0) { if (rn > tol * bn[r]) converged = false; }
            else { if (rn > 0.0) converged = false; }
        }
    }

    if (rsc == 1) { CK_CLEAN(cudaMemcpyAsync(d_sc, rips, R * 8, cudaMemcpyHostToDevice, ctx->stream)); f64_scale_rhs_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_xe64, d_sc); }
    CK_CLEAN(cudaEventRecord(ev1, ctx->stream));
    CK_CLEAN(cudaEventSynchronize(ev1));
    CK_CLEAN(cudaEventElapsedTime(&ms, ev0, ev1));
    if (out_matvecs) *out_matvecs = matvecs;
    if (out_restarts) *out_restarts = restarts;
    if (out_gpu_ms) *out_gpu_ms = (double)ms;
    rc = has_nan ? -3 : (converged ? 0 : 1);
    }

cleanup:
    return rc;
}

static double worst_of(double a, double b) { return (std::isnan(a) || b <= a) ? a : b; } // NaN-propagating max
static bool solve_args_ok(int R, int pm, double tol, int mi) { return R >= 1 && R <= 32 && pm >= 0 && pm <= 4 && (pm != 2 || R == 1) && std::isfinite(tol) && tol >= 0.0 && mi >= 0; }
// Full D x = b, ws_be64/bo64 -> ws_xe64/xo64 on ctx->stream (caller: mtx, ensure_full_ws_locked, b queued); rc as solve_schur, on the exact full FP64 residual.
static int solve_full_dev_locked(DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, double *out_max_res, int *out_matvecs, int *out_restarts, double *out_gpu_ms) {
    int hv = ctx->half_vol, rt = (prec_mode == 2) ? 1 : ((R <= 8) ? 8 : (R <= 16 ? 16 : 32)), grd = (int)(((size_t)hv * rt + 127) / 128), grd_red = (hv >= 65536) ? 336 : 84, rc = 0;
    double *to64 = (double*)ctx->ws_pool, rn2[32], bn2[32], rps[32], rips[32], mx = 0.0; bool bad = false, conv = true; cudaStream_t st = ctx->stream;
    int rsc = f64_check_rescale_locked(ctx, R, rt, ctx->ws_be64, ctx->ws_bo64, rps, rips);
    if (rsc < 0) { if (rsc == -3 && out_max_res) *out_max_res = NAN; return rsc; }
    auto by_rt = [&](auto f) { if (rt == 1) f(std::integral_constant<int, 1>{}); else if (rt == 8) f(std::integral_constant<int, 8>{}); else if (rt == 16) f(std::integral_constant<int, 16>{}); else f(std::integral_constant<int, 32>{}); };
    by_rt([&](auto tag) { constexpr int RT = decltype(tag)::value;
        auto hop = [&](int par, int mode, const Clover64 *cl, const double *xin, const double *xd, double *y) { hop_fused_mrhs_k<double, Clover64, RT><<<grd, 128, 0, st>>>(hv, par, mode, ctx->d_links12_64, cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, xd, y, R); };
        apply_cl_inv_t_k<double, Clover64, RT><<<grd, 128, 0, st>>>(hv, R, ctx->d_cl64_inv + hv, ctx->ws_bo64, ctx->ws_xo64); hop(0, 2, ctx->d_cl64, ctx->ws_xo64, ctx->ws_be64, ctx->ws_bt64); // ws_xo64 = A_oo^{-1} b_o; bt_e = b_e - D_eo ws_xo64
        int lm = 0; if ((rc = solve_schur_dev_locked(ctx, R, prec_mode, tol, max_iters, &lm, out_restarts, out_gpu_ms)) == -1 || rc == -2) return;
        if (out_matvecs) *out_matvecs = lm; if (lm > 0) f64_sub_inplace_k<<<((size_t)hv * 24 * R + 255) / 256, 256, 0, st>>>((size_t)hv * 24 * R, ctx->ws_xo64, to64); // x_o = A_oo^{-1} b_o - A_oo^{-1} D_oe x_e (exact reuse of launch_f64's to64!)
        hop(0, 4, ctx->d_cl64, ctx->ws_xo64, ctx->ws_xe64, ctx->ws_r64); hop(1, 4, ctx->d_cl64, ctx->ws_xe64, ctx->ws_xo64, to64); // D x, both parities
        cudaMemsetAsync(ctx->ws_n2, 0, R * 8, st); cudaMemsetAsync(ctx->ws_red, 0, R * 8, st); // errors surface via cudaGetLastError below
        const double *a[4] = {ctx->ws_be64, ctx->ws_bo64, ctx->ws_be64, ctx->ws_bo64}, *b[4] = {ctx->ws_r64, to64, nullptr, nullptr}; // ||b - D x||^2, ||b||^2
        for (int i = 0; i < 4; ++i) f64_norm2_acc_k<RT><<<grd_red, 256, 0, st>>>(hv, R, a[i], b[i], (i < 2) ? ctx->ws_n2 : ctx->ws_red); });
    if (rsc == 1 && rc != -1 && rc != -2) { unsigned gv = (unsigned)(((size_t)hv * 24 * R + 255) / 256);
        if (cudaMemcpyAsync(ctx->ws_sc, rips, R * 8, cudaMemcpyHostToDevice, st)) return -2;
        f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, prec_mode == 2, ctx->ws_xe64, ctx->ws_sc); f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, prec_mode == 2, ctx->ws_xo64, ctx->ws_sc); }
    if (rc == -1 || rc == -2) return rc; else if (cudaGetLastError() || cudaMemcpyAsync(rn2, ctx->ws_n2, R * 8, cudaMemcpyDeviceToHost, st)
        || cudaMemcpyAsync(bn2, ctx->ws_red, R * 8, cudaMemcpyDeviceToHost, st) || cudaStreamSynchronize(st)) return -2;
    for (int r = 0; r < R; ++r) { // non-finite (incl. b == 0 with r != 0 -> inf) -> -3, like solve_schur
        double rel = (!std::isfinite(rn2[r]) || !std::isfinite(bn2[r])) ? NAN : (bn2[r] > 0.0 ? sqrt(rn2[r] / bn2[r]) : (rn2[r] > 0.0 ? INFINITY : 0.0));
        bad = bad || !std::isfinite(rel); conv = conv && rel <= tol; mx = worst_of(mx, rel); }
    if (out_max_res) *out_max_res = mx; return bad ? -3 : (conv ? 0 : 1);
}

void* dirac_gpu_alloc_pinned(size_t bytes) { void *p = nullptr; return (bytes && cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) ? p : nullptr; }
void dirac_gpu_free_pinned(void *p) { if (p) cudaFreeHost(p); }
// Full even-odd solve of D x = b (host b_e, b_o in; x_e, x_o out). Returns as dirac_gpu_solve_schur_f64.
int dirac_gpu_solve_full_f64(DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, const double *h_be64, const double *h_bo64, double *h_xe64,
                             double *h_xo64, double *out_max_res, int *out_matvecs, int *out_restarts, double *out_gpu_ms) {
    if (!ctx || !h_be64 || !h_bo64 || !h_xe64 || !h_xo64 || !solve_args_ok(R, prec_mode, tol, max_iters)) return -1;
    int rc = 0; size_t nb = (size_t)ctx->half_vol * 24 * R * 8; std::lock_guard<std::mutex> lk(ctx->mtx);
    CK_CLEAN(ensure_full_ws_locked(ctx, R, prec_mode == 1 || prec_mode >= 3, false));
    CK_CLEAN(cudaMemcpyAsync(ctx->ws_be64, h_be64, nb, cudaMemcpyHostToDevice, ctx->stream)); CK_CLEAN(cudaMemcpyAsync(ctx->ws_bo64, h_bo64, nb, cudaMemcpyHostToDevice, ctx->stream));
    rc = solve_full_dev_locked(ctx, R, prec_mode, tol, max_iters, out_max_res, out_matvecs, out_restarts, out_gpu_ms);
    if (rc == 0 || rc == 1 || rc == -3) { CK_CLEAN(cudaMemcpyAsync(h_xe64, ctx->ws_xe64, nb, cudaMemcpyDeviceToHost, ctx->stream)); CK_CLEAN(cudaMemcpyAsync(h_xo64, ctx->ws_xo64, nb, cudaMemcpyDeviceToHost, ctx->stream)); }
cleanup: return (cudaStreamSynchronize(ctx->stream) != cudaSuccess) ? -2 : rc; // no copy outlives the call
}

// Pipeline: batch k solves on ctx->stream while stream_xfer drains x[k-1] and loads b[k+1] through ws_stage64. h_b_batches[k] = [b_e | b_o], h_x_batches[k] = [x_e | x_o],
// 2*half_vol*24*R doubles each (pinned to overlap). rc: -1/-2 abort, else worst batch (-3 > 1 > 0); *out_max_res worst (NaN wins); *out_total_ms wall time after the lock.
int dirac_gpu_solve_stream_f64(DiracGpuCtx *ctx, int n_batches, int R, int prec_mode, double tol, int max_iters,
                               const double *const *h_b_batches, double *const *h_x_batches, double *out_max_res, double *out_total_ms) {
    if (!ctx || n_batches < 1 || !h_b_batches || !h_x_batches || !solve_args_ok(R, prec_mode, tol, max_iters)) return -1; for (int k = 0; k < n_batches; ++k) if (!h_b_batches[k] || !h_x_batches[k]) return -1;
    int rc = 0, rk = 0; size_t nf = (size_t)ctx->half_vol * 24 * R, nb = nf * 8; double worst = 0.0, mr = 0.0; cudaStream_t st = ctx->stream, xf = ctx->stream_xfer;
    std::lock_guard<std::mutex> lk(ctx->mtx); auto t0 = std::chrono::steady_clock::now();
    CK_CLEAN(ensure_full_ws_locked(ctx, R, prec_mode == 1 || prec_mode >= 3, n_batches > 1));
    CK_CLEAN(cudaMemcpyAsync(ctx->ws_be64, h_b_batches[0], nb, cudaMemcpyHostToDevice, xf)); CK_CLEAN(cudaMemcpyAsync(ctx->ws_bo64, h_b_batches[0] + nf, nb, cudaMemcpyHostToDevice, xf));
    CK_CLEAN(cudaEventRecord(ctx->ws_ev_h2d, xf)); CK_CLEAN(cudaStreamWaitEvent(st, ctx->ws_ev_h2d, 0)); // binds batch 0 before the re-record
    if (n_batches > 1) { CK_CLEAN(cudaMemcpyAsync(ctx->ws_stage64, h_b_batches[1], 2 * nb, cudaMemcpyHostToDevice, xf)); CK_CLEAN(cudaEventRecord(ctx->ws_ev_h2d, xf)); }
    for (int k = 0; k < n_batches; ++k) {
        if ((rk = solve_full_dev_locked(ctx, R, prec_mode, tol, max_iters, &mr, nullptr, nullptr, nullptr)) == -1 || rk == -2) { rc = rk; goto cleanup; }
        worst = worst_of(worst, mr); rc = (rc == -3 || rk == -3) ? -3 : ((rc == 1 || rk == 1) ? 1 : 0);
        if (k + 1 < n_batches) { CK_CLEAN(cudaStreamWaitEvent(st, ctx->ws_ev_h2d, 0)); // stage holds b[k+1]: move it in, park x[k]; xf drains x[k], loads b[k+2]
            CK_CLEAN(cudaMemcpyAsync(ctx->ws_be64, ctx->ws_stage64, nb, cudaMemcpyDeviceToDevice, st)); CK_CLEAN(cudaMemcpyAsync(ctx->ws_bo64, ctx->ws_stage64 + nf, nb, cudaMemcpyDeviceToDevice, st));
            CK_CLEAN(cudaMemcpyAsync(ctx->ws_stage64, ctx->ws_xe64, nb, cudaMemcpyDeviceToDevice, st)); CK_CLEAN(cudaMemcpyAsync(ctx->ws_stage64 + nf, ctx->ws_xo64, nb, cudaMemcpyDeviceToDevice, st));
            CK_CLEAN(cudaEventRecord(ctx->ws_ev_d2h, st)); CK_CLEAN(cudaStreamWaitEvent(xf, ctx->ws_ev_d2h, 0)); CK_CLEAN(cudaMemcpyAsync(h_x_batches[k], ctx->ws_stage64, 2 * nb, cudaMemcpyDeviceToHost, xf));
            if (k + 2 < n_batches) { CK_CLEAN(cudaMemcpyAsync(ctx->ws_stage64, h_b_batches[k + 2], 2 * nb, cudaMemcpyHostToDevice, xf)); CK_CLEAN(cudaEventRecord(ctx->ws_ev_h2d, xf)); }
        } else { CK_CLEAN(cudaMemcpyAsync(h_x_batches[k], ctx->ws_xe64, nb, cudaMemcpyDeviceToHost, st)); CK_CLEAN(cudaMemcpyAsync(h_x_batches[k] + nf, ctx->ws_xo64, nb, cudaMemcpyDeviceToHost, st)); }
    }
cleanup: if ((cudaStreamSynchronize(xf) != cudaSuccess) | (cudaStreamSynchronize(st) != cudaSuccess)) rc = -2; // no copy outlives the call
    if (out_max_res) *out_max_res = worst; if (out_total_ms) *out_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); return rc;
}

// Allocate after the solver and projection workspaces. Keep a margin for lazy CUDA/cuBLAS
// allocations. The basis belongs to this call only: callers can change it between sources.
static cudaError_t distill_alloc_basis(double **basis, size_t slice_bytes, size_t all_bytes,
                                       bool &cache_all) {
    size_t available, total;
    cudaError_t status = cudaMemGetInfo(&available, &total);
    if (status != cudaSuccess)
        return status;

    constexpr size_t reserve = 512ULL << 20;
    cache_all = false;
    if (available >= reserve && all_bytes <= available - reserve) {
        double *full = nullptr;
        status = cudaMalloc(&full, all_bytes);
        if (status == cudaSuccess) {
            *basis = full;
            cache_all = true;
            return cudaSuccess;
        }
        // Free memory can change between the query and allocation. Only recover from OOM.
        if (status != cudaErrorMemoryAllocation)
            return status;
        status = cudaGetLastError();
        if (status != cudaSuccess && status != cudaErrorMemoryAllocation)
            return status;
    }
    return cudaMalloc(basis, slice_bytes);
}

// D19c: tau[t_sink] = V(t_sink)^H D^{-1} V(t_src) for all t_sink, fully on the GPU (build_perambulator_slice semantics). h_v_all = [lt][(3*v3) x n_ev] C64
// col-major; h_taus = [lt][(4*n_ev) x (4*n_ev)] C64 col-major (row sp_sink*n_ev + k_sink, col sp_src*n_ev + k_src). rc and out_* as dirac_gpu_solve_stream_f64.
int dirac_gpu_distill_slice(DiracGpuCtx *ctx, int t_src, int n_ev, int batch_R, int prec_mode, double tol, int max_iters,
                            const double *h_v_all, double *h_taus, double *out_max_res, double *out_total_ms) {
    if (!ctx || !h_v_all || !h_taus || t_src < 0 || t_src >= ctx->lt || n_ev < 1 || n_ev > 3 * ctx->lx * ctx->ly * ctx->lz || !solve_args_ok(batch_R, prec_mode, tol, max_iters)) return -1;
    int v3 = ctx->lx * ctx->ly * ctx->lz, dim = 4 * n_ev, is_soa1 = (prec_mode == 2), rc = 0, rk = 0; cudaStream_t st = ctx->stream;
    size_t v_slice_d = (size_t)3 * v3 * n_ev * 2, v_slice_bytes = v_slice_d * 8, all_v_bytes = (size_t)ctx->lt * v_slice_bytes, proj_bytes = (size_t)n_ev * 4 * batch_R * 16;
    bool cache_all = false;
    double worst = 0.0, mr = 0.0, *d_v = nullptr, *d_proj = nullptr, *d_x_slice = nullptr, *h_proj = (double*)malloc(proj_bytes);
    if (!h_proj) return -2;
    const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    std::lock_guard<std::mutex> lk(ctx->mtx); auto t0 = std::chrono::steady_clock::now();
    CK_CLEAN(ensure_full_ws_locked(ctx, batch_R, prec_mode == 1 || prec_mode >= 3, false));
    if (!ctx->cublas && cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) { ctx->cublas = nullptr; rc = -2; goto cleanup; }
    if (cublasSetStream(ctx->cublas, st) != CUBLAS_STATUS_SUCCESS || (size_t)3 * v3 * 4 * batch_R * 16 > (size_t)ctx->half_vol * 24 * ctx->ws_R * 8 * 4) { rc = -2; goto cleanup; }
    d_x_slice = (double*)ctx->ws_pool; // ws_pool is idle once solve_full_dev_locked returns (it ends with a stream sync); size checked above
    CK_CLEAN(cudaMalloc(&d_proj, proj_bytes));
    CK_CLEAN(distill_alloc_basis(&d_v, v_slice_bytes, all_v_bytes, cache_all));
    if (cache_all) CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all, all_v_bytes, cudaMemcpyHostToDevice, st)); // else one slice at a time (VRAM-safe for large n_ev)
    for (int r0 = 0; r0 < dim; r0 += batch_R) {
        int b_cur = (dim - r0 < batch_R) ? dim - r0 : batch_R, grd = (v3 * b_cur + 255) / 256; size_t nb = (size_t)ctx->half_vol * 24 * b_cur * 8;
        CK_CLEAN(cudaMemsetAsync(ctx->ws_be64, 0, nb, st)); CK_CLEAN(cudaMemsetAsync(ctx->ws_bo64, 0, nb, st));
        if (!cache_all) CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all + (size_t)t_src * v_slice_d, v_slice_bytes, cudaMemcpyHostToDevice, st)); // t_sink loop overwrote it
        distill_build_rhs_k<<<grd, 256, 0, st>>>(ctx->lx, ctx->ly, ctx->lz, t_src, n_ev, r0, b_cur, is_soa1, ctx->half_vol, d_v + (cache_all ? (size_t)t_src * v_slice_d : 0), ctx->ws_be64, ctx->ws_bo64);
        CK_CLEAN(cudaGetLastError());
        if ((rk = solve_full_dev_locked(ctx, b_cur, prec_mode, tol, max_iters, &mr, nullptr, nullptr, nullptr)) == -1 || rk == -2) { rc = rk; goto cleanup; }
        worst = worst_of(worst, mr); rc = (rc == -3 || rk == -3) ? -3 : ((rc == 1 || rk == 1) ? 1 : 0);
        for (int t = 0; t < ctx->lt; ++t) {
            if (!cache_all) CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all + (size_t)t * v_slice_d, v_slice_bytes, cudaMemcpyHostToDevice, st));
            distill_gather_tslice_k<<<grd, 256, 0, st>>>(ctx->lx, ctx->ly, ctx->lz, t, b_cur, is_soa1, ctx->half_vol, ctx->ws_xe64, ctx->ws_xo64, d_x_slice);
            CK_CLEAN(cudaGetLastError()); // proj (n_ev x 4*b_cur) = V(t)^H x_slice
            if (cublasZgemm(ctx->cublas, CUBLAS_OP_C, CUBLAS_OP_N, n_ev, 4 * b_cur, 3 * v3, &one, (const cuDoubleComplex*)(d_v + (cache_all ? (size_t)t * v_slice_d : 0)), 3 * v3,
                            (const cuDoubleComplex*)d_x_slice, 3 * v3, &zero, (cuDoubleComplex*)d_proj, n_ev) != CUBLAS_STATUS_SUCCESS) { rc = -2; goto cleanup; }
            CK_CLEAN(cudaMemcpyAsync(h_proj, d_proj, (size_t)n_ev * 4 * b_cur * 16, cudaMemcpyDeviceToHost, st)); CK_CLEAN(cudaStreamSynchronize(st));
            for (int sp = 0; sp < 4; ++sp) for (int j = 0; j < b_cur; ++j) // proj column sp*b_cur + j -> tau column r0 + j, rows sp*n_ev .. +n_ev
                memcpy(h_taus + ((size_t)t * dim * dim + (size_t)(r0 + j) * dim + (size_t)sp * n_ev) * 2, h_proj + (size_t)(sp * b_cur + j) * n_ev * 2, (size_t)n_ev * 16);
        }
    }
cleanup: if (cudaStreamSynchronize(st) != cudaSuccess) rc = -2; // no copy or GEMM outlives the call
    cudaFree(d_v); cudaFree(d_proj); free(h_proj);
    if (out_max_res) *out_max_res = worst; if (out_total_ms) *out_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); return rc;
}
} // extern "C"
#include "dirac_mg.cuh"
