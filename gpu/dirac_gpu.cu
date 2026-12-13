// Bismuth RTX 5080 (Blackwell sm_120) Multi-RHS 4D Wilson-Clover CUDA Engine.
// 100% device-resident mixed-precision f64/f32/scaled-f16 solvers + coalesced reductions +
// fair SoA-site R=1 baseline. Exact openQCD 2.4.3 chiral basis & anti-periodic time BC.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct Clover32 { float d[2][6]; float u[2][15][2]; };
struct Clover64 { double d[2][6]; double u[2][15][2]; };

struct DiracGpuCtx {
    int lt, lx, ly, lz, vol, half_vol;
    float  *d_links12;    // [vol * 4 * 12]
    double *d_links12_64; // [vol * 4 * 12]
    __half *d_links12_h;  // [vol * 4 * 12]
    Clover32 *d_cl, *d_cl_inv;
    Clover64 *d_cl64, *d_cl64_inv;
    int *d_fwd, *d_bwd;
    uint8_t *d_twrap;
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
        T sf = (mu == 0 && (wrap & 1)) ? (T)0.5 : (T)-0.5;
        T sb = (mu == 0 && (wrap & 2)) ? (T)0.5 : (T)-0.5;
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
    } else if (mode == 2) {
        // K = A_ee^{-1} D_eo tmp_o (pure clover_inv * acc, zero x_diag read!)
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
        apply_clover_reg(cl_arr + id, xd, cd);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = cd[k] - acc[k];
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
    float sc = (mx > 0.0f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
    float inv = (mx > 0.0f) ? (32768.0f / mx) : 0.0f;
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

template <int R_TILE>
__global__ void hop_fused_mrhs_fp16_k(
    int half_vol, int parity_out, int mode,
    const __half *__restrict__ links12_h, const Clover32 *__restrict__ cl_arr,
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
        float sf = ((mu == 0 && (wrap & 1)) ? 0.5f : -0.5f) * __ldg(x_sc + (size_t)nf * R + r);
        float sb = ((mu == 0 && (wrap & 2)) ? 0.5f : -0.5f) * __ldg(x_sc + (size_t)nb * R + r);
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
        float sc = (mx > 0.0f) ? (mx * (1.0f / 32768.0f)) : 1.0f;
        float inv = (mx > 0.0f) ? (32768.0f / mx) : 0.0f;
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

// On-GPU exact f64 residual `r64 = bt64 - ax64` and per-RHS `norm2(r64)` (100% coalesced!).
template <int R_TILE>
__global__ void f64_sub_norm_k(
    int half_vol, int R, const double *__restrict__ bt, const double *__restrict__ ax,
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
                    double d = bt[idx] - ax[idx];
                    r64[idx] = d; sn += d * d;
                }
            } else {
                size_t base = (size_t)s * 24 * R + r;
                #pragma unroll
                for (int k = 0; k < 24; ++k) {
                    size_t idx = base + (size_t)k * R;
                    double d = bt[idx] - ax[idx];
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
template <int R_TILE>
__global__ void apply_cl_inv_f32_k(int half_vol, int R, const Clover32 *__restrict__ cl_inv, const float *__restrict__ in, float *__restrict__ out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = (R_TILE == 1) ? tid : (tid / R_TILE);
    int r = (R_TILE == 1) ? 0   : (tid % R_TILE);
    if (s >= half_vol || r >= R) return;
    float x[24], y[24];
    if (R_TILE == 1) {
        #pragma unroll
        for (int k = 0; k < 24; ++k) x[k] = __ldg(in + (size_t)k * half_vol + s);
        apply_clover_reg(cl_inv + s, x, y);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[(size_t)k * half_vol + s] = y[k];
    } else {
        const float *pi = in + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) x[k] = __ldg(pi + (size_t)k * R);
        apply_clover_reg(cl_inv + s, x, y);
        float *po = out + (size_t)s * 24 * R + r;
        #pragma unroll
        for (int k = 0; k < 24; ++k) po[(size_t)k * R] = y[k];
    }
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

extern "C" {

DiracGpuCtx* dirac_gpu_create(
    int lt, int lx, int ly, int lz,
    const float *links12_f32, const Clover32 *cl_f32, const Clover32 *cl_inv_f32,
    const double *links12_f64, const Clover64 *cl_f64, const Clover64 *cl_inv_f64,
    const int *fwd, const int *bwd, const uint8_t *twrap
) {
    DiracGpuCtx *ctx = new DiracGpuCtx();
    ctx->lt = lt; ctx->lx = lx; ctx->ly = ly; ctx->lz = lz;
    ctx->vol = lt * lx * ly * lz; ctx->half_vol = ctx->vol / 2;
    size_t l_n = (size_t)ctx->vol * 4 * 12;
    CK(cudaStreamCreate(&ctx->stream));
    CK(cudaMalloc(&ctx->d_links12, l_n * sizeof(float)));
    CK(cudaMalloc(&ctx->d_links12_64, l_n * sizeof(double)));
    CK(cudaMalloc(&ctx->d_links12_h, l_n * sizeof(__half)));
    CK(cudaMalloc(&ctx->d_cl, (size_t)ctx->vol * sizeof(Clover32)));
    CK(cudaMalloc(&ctx->d_cl_inv, (size_t)ctx->vol * sizeof(Clover32)));
    CK(cudaMalloc(&ctx->d_cl64, (size_t)ctx->vol * sizeof(Clover64)));
    CK(cudaMalloc(&ctx->d_cl64_inv, (size_t)ctx->vol * sizeof(Clover64)));
    CK(cudaMalloc(&ctx->d_fwd, (size_t)ctx->vol * 4 * sizeof(int)));
    CK(cudaMalloc(&ctx->d_bwd, (size_t)ctx->vol * 4 * sizeof(int)));
    CK(cudaMalloc(&ctx->d_twrap, (size_t)ctx->vol * sizeof(uint8_t)));
    CK(cudaMemcpyAsync(ctx->d_links12, links12_f32, l_n * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_links12_64, links12_f64, l_n * sizeof(double), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_cl, cl_f32, (size_t)ctx->vol * sizeof(Clover32), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_cl_inv, cl_inv_f32, (size_t)ctx->vol * sizeof(Clover32), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_cl64, cl_f64, (size_t)ctx->vol * sizeof(Clover64), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_cl64_inv, cl_inv_f64, (size_t)ctx->vol * sizeof(Clover64), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_fwd, fwd, (size_t)ctx->vol * 4 * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_bwd, bwd, (size_t)ctx->vol * 4 * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    CK(cudaMemcpyAsync(ctx->d_twrap, twrap, (size_t)ctx->vol * sizeof(uint8_t), cudaMemcpyHostToDevice, ctx->stream));
    f32_to_f16_arr<<<(l_n + 255) / 256, 256, 0, ctx->stream>>>(ctx->d_links12, ctx->d_links12_h, l_n);
    CK(cudaStreamSynchronize(ctx->stream));
    return ctx;
}

void dirac_gpu_destroy(DiracGpuCtx *ctx) {
    if (!ctx) return;
    cudaFree(ctx->d_links12); cudaFree(ctx->d_links12_64); cudaFree(ctx->d_links12_h);
    cudaFree(ctx->d_cl); cudaFree(ctx->d_cl_inv); cudaFree(ctx->d_cl64); cudaFree(ctx->d_cl64_inv);
    cudaFree(ctx->d_fwd); cudaFree(ctx->d_bwd); cudaFree(ctx->d_twrap);
    cudaStreamDestroy(ctx->stream);
    delete ctx;
}

int dirac_gpu_bench_schur(
    DiracGpuCtx *ctx, int R, int prec_mode, int iters,
    const float *h_x, float *h_y, double *out_ms_per_op
) {
    if (!ctx || R <= 0 || iters <= 0) return -1;
    size_t n_f = (size_t)ctx->half_vol * 24 * R;
    float *d_x = nullptr, *d_y = nullptr, *d_t = nullptr;
    CK_INT(cudaMalloc(&d_x, n_f * 4)); CK_INT(cudaMalloc(&d_y, n_f * 4)); CK_INT(cudaMalloc(&d_t, n_f * 4));
    CK_INT(cudaMemcpyAsync(d_x, h_x, n_f * 4, cudaMemcpyHostToDevice, ctx->stream));
    cudaEvent_t ev0, ev1; CK_INT(cudaEventCreate(&ev0)); CK_INT(cudaEventCreate(&ev1));
    int blk = 128;
    if (prec_mode == 2) {
        int grd = (ctx->half_vol + blk - 1) / blk;
        auto run1 = [&]() {
            hop_fused_mrhs_k<float, Clover32, 1><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_x, nullptr, d_t, 1);
            hop_fused_mrhs_k<float, Clover32, 1><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_t, d_x, d_y, 1);
        };
        for (int i = 0; i < 3; ++i) run1();
        CK_INT(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) run1();
        CK_INT(cudaEventRecord(ev1, ctx->stream));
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
        CK_INT(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) launch();
        CK_INT(cudaEventRecord(ev1, ctx->stream));
    } else {
        int rtile = (R <= 8) ? 8 : (R <= 16 ? 16 : 32);
        size_t n_sc = (size_t)ctx->half_vol * R;
        __half *hx, *ht, *hy; float *sx, *st, *sy;
        CK_INT(cudaMalloc(&hx, n_f*2)); CK_INT(cudaMalloc(&ht, n_f*2)); CK_INT(cudaMalloc(&hy, n_f*2));
        CK_INT(cudaMalloc(&sx, n_sc*4)); CK_INT(cudaMalloc(&st, n_sc*4)); CK_INT(cudaMalloc(&sy, n_sc*4));
        int grd = (int)(((size_t)ctx->half_vol * rtile + blk - 1) / blk);
        if (rtile == 8) pack_scaled_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        else if (rtile == 16) pack_scaled_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        else pack_scaled_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_x, hx, sx);
        auto launch16 = [&]() {
            if (rtile == 8) {
                hop_fused_mrhs_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<8><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, nullptr, nullptr, R);
            } else if (rtile == 16) {
                hop_fused_mrhs_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<16><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, nullptr, nullptr, R);
            } else {
                hop_fused_mrhs_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, hx, sx, nullptr, nullptr, ht, st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<32><<<grd, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, ht, st, hx, sx, hy, sy, nullptr, nullptr, R);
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
    float ms = 0.0f; CK_INT(cudaEventElapsedTime(&ms, ev0, ev1));
    if (out_ms_per_op) *out_ms_per_op = (double)ms / (double)iters;
    if (h_y) CK_INT(cudaMemcpyAsync(h_y, d_y, n_f * 4, cudaMemcpyDeviceToHost, ctx->stream));
    CK_INT(cudaStreamSynchronize(ctx->stream));
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    return 0;
}

// 100% ON-GPU Mixed-Precision Even-Odd Solver (outer f64 defect correction + inner f32 / scaled-f16 BiCGStab).
// Zero PCIe transfers between restarts! Automatically falls back from scaled-FP16 -> FP32 on stagnation.
int dirac_gpu_solve_schur_f64(
    DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters,
    const double *h_bt64, double *h_xe64, int *out_matvecs, int *out_restarts, double *out_gpu_ms
) {
    if (!ctx || R <= 0 || R > 32) return -1;
    int is_soa1 = (prec_mode == 2) ? 1 : 0;
    int rtile = is_soa1 ? 1 : ((R <= 8) ? 8 : (R <= 16 ? 16 : 32));
    size_t nf = (size_t)ctx->half_vol * 24 * R;
    // Minimal VRAM footprint: only 3 f64 buffers (d_bt64, d_xe64, d_r64) + 1 contiguous f32 pool (8*nf floats,
    // whose first 2*nf floats double as d_to64 during outer f64 residual -> saves 3.82 GiB on Em1 R=32!).
    double *d_bt64, *d_xe64, *d_r64;
    CK_INT(cudaMalloc(&d_bt64, nf*8)); CK_INT(cudaMalloc(&d_xe64, nf*8)); CK_INT(cudaMalloc(&d_r64, nf*8));
    float *d_pool;
    CK_INT(cudaMalloc(&d_pool, nf * 8 * sizeof(float)));
    float *d_p = d_pool, *d_v = d_pool + nf, *d_r = d_pool + 2*nf, *d_r0 = d_pool + 3*nf;
    float *d_s = d_pool + 4*nf, *d_t = d_pool + 5*nf, *d_dx = d_pool + 6*nf, *d_to = d_pool + 7*nf;
    double *d_to64 = (double*)d_pool; // Aliases d_p + d_v (never live during outer f64 check!)
    __half *d_hx = nullptr, *d_ht = nullptr; float *d_sx = nullptr, *d_st = nullptr;
    if (prec_mode == 1 || prec_mode == 3 || prec_mode == 4) {
        size_t nsc = (size_t)ctx->half_vol * R;
        CK_INT(cudaMalloc(&d_hx, nf*2)); CK_INT(cudaMalloc(&d_ht, nf*2));
        CK_INT(cudaMalloc(&d_sx, nsc*4)); CK_INT(cudaMalloc(&d_st, nsc*4));
    }
    double *d_red, *d_n2, *d_al, *d_om, *d_bt, *d_sc, *d_invsc; uint8_t *d_act;
    CK_INT(cudaMalloc(&d_red, 64*8)); CK_INT(cudaMalloc(&d_n2, 32*8));
    CK_INT(cudaMalloc(&d_al, 64*8)); CK_INT(cudaMalloc(&d_om, 64*8)); CK_INT(cudaMalloc(&d_bt, 64*8));
    CK_INT(cudaMalloc(&d_sc, 32*8)); CK_INT(cudaMalloc(&d_invsc, 32*8)); CK_INT(cudaMalloc(&d_act, 32));

    CK_INT(cudaMemcpyAsync(d_bt64, h_bt64, nf*8, cudaMemcpyHostToDevice, ctx->stream));
    CK_INT(cudaMemsetAsync(d_xe64, 0, nf*8, ctx->stream));
    CK_INT(cudaMemsetAsync(d_r64, 0, nf*8, ctx->stream));

    int blk = 128;
    int grd_op = (int)(((size_t)ctx->half_vol * rtile + blk - 1) / blk);
    int grd_vec24 = (int)(((size_t)ctx->half_vol * 24 * R + 255) / 256);
    int grd_red = (ctx->half_vol >= 65536) ? 336 : 84; // 4x or 1x SM count on RTX 5080 (84 SMs)

    auto launch_f64 = [&]() {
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
    };
    auto launch_sub_n2 = [&](double *h_out_n2) {
        cudaMemsetAsync(d_n2, 0, R * 8, ctx->stream);
        // In-place r64 = bt64 - r64 (ax64)
        if (rtile == 1) f64_sub_norm_k<1><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, 1, d_bt64, d_r64, d_r64, d_n2);
        else if (rtile == 8) f64_sub_norm_k<8><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_bt64, d_r64, d_r64, d_n2);
        else if (rtile == 16) f64_sub_norm_k<16><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_bt64, d_r64, d_r64, d_n2);
        else f64_sub_norm_k<32><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_bt64, d_r64, d_r64, d_n2);
        cudaMemcpyAsync(h_out_n2, d_n2, R * 8, cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
    };
    auto dot_coal = [&](const float *a, const float *b, double *h_dot, double *h_n2) {
        if (h_dot) cudaMemsetAsync(d_red, 0, R * 16, ctx->stream);
        if (h_n2)  cudaMemsetAsync(d_n2, 0, R * 8, ctx->stream);
        double *pd = h_dot ? d_red : nullptr, *pn = h_n2 ? d_n2 : nullptr;
        if (rtile == 1) dot_coal_mrhs_k<1><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, 1, a, b, pd, pn);
        else if (rtile == 8) dot_coal_mrhs_k<8><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, a, b, pd, pn);
        else if (rtile == 16) dot_coal_mrhs_k<16><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, a, b, pd, pn);
        else dot_coal_mrhs_k<32><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, a, b, pd, pn);
        if (h_dot) cudaMemcpyAsync(h_dot, d_red, R * 16, cudaMemcpyDeviceToHost, ctx->stream);
        if (h_n2)  cudaMemcpyAsync(h_n2, d_n2, R * 8, cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
    };

    int cur_prec = prec_mode; // 0=FP32, 1=FP16, 2=Fair R=1 SoA, 3=FP16 Poly2 (I-K^2), 4=FP16 Poly4 (I-K^4) + FP32 final!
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
            // Poly2: (I - K^2), Poly4: (I - K^4) completely in 9.38 TFLOP/s scaled-FP16!
            int steps = (cur_prec == 4) ? 4 : 2;
            auto run_poly = [&](auto tag) {
                constexpr int RT = decltype(tag)::value;
                pack_scaled_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                for (int k = 0; k < steps - 1; ++k) {
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, d_hx, d_sx, nullptr, nullptr, R);
                }
                hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 2, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            };
            if (rtile == 8) run_poly(std::integral_constant<int, 8>{});
            else if (rtile == 16) run_poly(std::integral_constant<int, 16>{});
            else run_poly(std::integral_constant<int, 32>{});
        } else {
            if (rtile == 8) {
                pack_scaled_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            } else if (rtile == 16) {
                pack_scaled_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                hop_fused_mrhs_fp16_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 1, ctx->d_links12_h, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, xin, yout, R);
            } else {
                pack_scaled_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);
                hop_fused_mrhs_fp16_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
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

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, ctx->stream);

    double bn[32], rn2[32], sc[32], inv_sc[32];
    launch_sub_n2(rn2); // d_ax64 == 0 -> computes norm2(bt64) and r64 = bt64!
    for (int r = 0; r < R; ++r) bn[r] = fmax(sqrt(rn2[r]), 1e-300);

    int matvecs = 0, restarts = 0;
    double prev_max_rel = 1e9;
    double rho[64], al[64], om[64], bt[64], h_red[64], h_red2[64], h_n2[32];
    uint8_t act[32];

    while (matvecs < max_iters && restarts < 14) {
        restarts++;
        if (restarts > 1) { launch_f64(); launch_sub_n2(rn2); }
        double max_rel = 0.0;
        for (int r = 0; r < R; ++r) {
            double rn = sqrt(rn2[r]), rel = rn / bn[r];
            if (rel > tol * 0.4) { sc[r] = rn; inv_sc[r] = 1.0 / rn; act[r] = 1; max_rel = fmax(max_rel, rel); }
            else { sc[r] = 0.0; inv_sc[r] = 0.0; act[r] = 0; }
        }
        if (max_rel <= tol * 0.4) break;
        if ((cur_prec == 1 || cur_prec == 3 || cur_prec == 4) && restarts > 2 && max_rel > 0.5 * prev_max_rel) cur_prec = 0;
        prev_max_rel = max_rel;

        cudaMemcpyAsync(d_invsc, inv_sc, R*8, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(d_sc, sc, R*8, cudaMemcpyHostToDevice, ctx->stream);
        f64_to_f32_scaled_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_r64, d_invsc, d_r, d_r0);
        if (cur_prec == 3 || cur_prec == 4) {
            if (rtile == 8) apply_cl_inv_f32_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, ctx->d_cl_inv, d_r0, d_r);
            else if (rtile == 16) apply_cl_inv_f32_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, ctx->d_cl_inv, d_r0, d_r);
            else apply_cl_inv_f32_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, ctx->d_cl_inv, d_r0, d_r);
            cudaMemcpyAsync(d_r0, d_r, nf*4, cudaMemcpyDeviceToDevice, ctx->stream);
        }
        cudaMemsetAsync(d_p, 0, nf*4, ctx->stream);
        cudaMemsetAsync(d_v, 0, nf*4, ctx->stream);
        cudaMemsetAsync(d_dx, 0, nf*4, ctx->stream);
        for (int r = 0; r < R; ++r) { rho[r*2]=1; rho[r*2+1]=0; al[r*2]=1; al[r*2+1]=0; om[r*2]=1; om[r*2+1]=0; }

        double inner_tol = fmax(tol * 0.25 / max_rel, (cur_prec == 1 || cur_prec == 3 || cur_prec == 4) ? 4e-3 : 3e-6);
        int lim_mv = matvecs + ((max_iters - matvecs < 260) ? (max_iters - matvecs) : 260);
        if (cur_prec == 3 || cur_prec == 4) {
            dot_coal(d_r0, d_r, h_red, h_n2);
            double r0n = 0.0; for (int r = 0; r < R; ++r) r0n = fmax(r0n, sqrt(h_n2[r]));
            inner_tol *= fmax(r0n, 1e-12);
        } else {
            for (int r = 0; r < R; ++r) { h_red[r*2] = act[r] ? 1.0 : 0.0; h_red[r*2+1] = 0.0; }
        }
        while (matvecs < lim_mv) {
            int any_act = 0;
            for (int r = 0; r < R; ++r) {
                if (!act[r] || hypot(h_red[r*2], h_red[r*2+1]) < 1e-30) { act[r]=0; bt[r*2]=0; bt[r*2+1]=0; continue; }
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
            if (rtile == 1) bicg_p_upd_fast_k<1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, d_r, d_v, d_p, d_om, d_bt, d_act);
            else if (rtile == 8) bicg_p_upd_fast_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_p, d_om, d_bt, d_act);
            else if (rtile == 16) bicg_p_upd_fast_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_p, d_om, d_bt, d_act);
            else bicg_p_upd_fast_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_p, d_om, d_bt, d_act);
            apply_inner(d_p, d_v); matvecs++;
            dot_coal(d_r0, d_v, h_red2, nullptr);
            for (int r = 0; r < R; ++r) {
                if (!act[r] || hypot(h_red2[r*2], h_red2[r*2+1]) < 1e-30) { act[r]=0; al[r*2]=0; al[r*2+1]=0; }
                else cdiv_d(h_red[r*2], h_red[r*2+1], h_red2[r*2], h_red2[r*2+1], al[r*2], al[r*2+1]);
            }
            cudaMemcpyAsync(d_al, al, R*16, cudaMemcpyHostToDevice, ctx->stream);
            if (rtile == 1) bicg_s_upd_fast_k<1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, d_r, d_v, d_s, d_al);
            else if (rtile == 8) bicg_s_upd_fast_k<8><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_s, d_al);
            else if (rtile == 16) bicg_s_upd_fast_k<16><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_s, d_al);
            else bicg_s_upd_fast_k<32><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_r, d_v, d_s, d_al);
            apply_inner(d_s, d_t); matvecs++;
            // FUSED dot(t, s) AND norm2(t) in ONE coalesced GDDR7 pass!
            dot_coal(d_t, d_s, h_red2, h_n2);
            for (int r = 0; r < R; ++r) {
                if (!act[r] || h_n2[r] < 1e-30) { om[r*2]=0; om[r*2+1]=0; }
                else { om[r*2] = h_red2[r*2]/h_n2[r]; om[r*2+1] = h_red2[r*2+1]/h_n2[r]; }
            }
            cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream);
            cudaMemcpyAsync(d_act, act, R, cudaMemcpyHostToDevice, ctx->stream);
            // FUSED dx/r update + norm2(r) + next rho_new = <r0, r> in ONE coalesced pass!
            cudaMemsetAsync(d_red, 0, R * 16, ctx->stream);
            cudaMemsetAsync(d_n2, 0, R * 8, ctx->stream);
            if (rtile == 1) bicg_xr_norm_rho_k<1><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, 1, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            else if (rtile == 8) bicg_xr_norm_rho_k<8><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            else if (rtile == 16) bicg_xr_norm_rho_k<16><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            else bicg_xr_norm_rho_k<32><<<grd_red, 256, 0, ctx->stream>>>(ctx->half_vol, R, d_r0, d_p, d_s, d_t, d_dx, d_r, d_al, d_om, d_act, d_red, d_n2);
            for (int r = 0; r < R; ++r) { rho[r*2] = h_red[r*2]; rho[r*2+1] = h_red[r*2+1]; }
            cudaMemcpyAsync(h_red, d_red, R * 16, cudaMemcpyDeviceToHost, ctx->stream);
            cudaMemcpyAsync(h_n2, d_n2, R * 8, cudaMemcpyDeviceToHost, ctx->stream);
            cudaStreamSynchronize(ctx->stream);
            int rem = 0;
            for (int r = 0; r < R; ++r) {
                if (!act[r]) continue;
                if (sqrt(h_n2[r]) <= inner_tol || hypot(om[r*2], om[r*2+1]) < 1e-30) act[r] = 0;
                else rem = 1;
            }
            if (!rem) break;
        }
        if (cur_prec == 3 || cur_prec == 4) {
            // Post-map: Poly2 -> (I + K) y; Poly4 -> (I + K)(I + K^2) y = y + K(y + K(y + K y)) via Horner in FP16!
            int deg = (cur_prec == 4) ? 3 : 1;
            auto post_poly = [&](auto tag) {
                constexpr int RT = decltype(tag)::value;
                cudaMemcpyAsync(d_to, d_dx, nf*4, cudaMemcpyDeviceToDevice, ctx->stream);
                for (int k = 0; k < deg; ++k) {
                    pack_scaled_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, d_to, d_hx, d_sx);
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 1, 0, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_hx, d_sx, nullptr, nullptr, d_ht, d_st, nullptr, nullptr, R);
                    hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, 3, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d_ht, d_st, nullptr, nullptr, nullptr, nullptr, d_dx, d_to, R);
                }
            };
            if (rtile == 8) post_poly(std::integral_constant<int, 8>{});
            else if (rtile == 16) post_poly(std::integral_constant<int, 16>{});
            else post_poly(std::integral_constant<int, 32>{});
            f32_accum_to_f64_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_to, d_sc, d_xe64);
        } else {
            f32_accum_to_f64_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_dx, d_sc, d_xe64);
        }
    }

    cudaEventRecord(ev1, ctx->stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (out_matvecs) *out_matvecs = matvecs;
    if (out_restarts) *out_restarts = restarts;
    if (out_gpu_ms) *out_gpu_ms = (double)ms;
    CK_INT(cudaMemcpyAsync(h_xe64, d_xe64, nf*8, cudaMemcpyDeviceToHost, ctx->stream));
    CK_INT(cudaStreamSynchronize(ctx->stream));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_bt64); cudaFree(d_xe64); cudaFree(d_r64); cudaFree(d_pool);
    if (d_hx) { cudaFree(d_hx); cudaFree(d_ht); cudaFree(d_sx); cudaFree(d_st); }
    cudaFree(d_red); cudaFree(d_n2); cudaFree(d_al); cudaFree(d_om); cudaFree(d_bt); cudaFree(d_sc); cudaFree(d_invsc); cudaFree(d_act);
    return 0;
}

} // extern "C"
