// Hop lab: variants of the Duet2 half-step, timed against the released kernel on the same field and start vector.
//   TG      time legs skip the link product where the stored link is the identity (temporal gauge), flag per slot
//   PACKED  link products in packed half2 FMAs (two multiply-adds per instruction), links stored pre-expanded
// The spinor format is Duet2's, with a variable ceiling: PACKED needs 8192 so three-colour sums stay below 65504.
#include "lean.cuh"
enum { TG = 1, PACKED = 2 };

template<int unit16>
__device__ __forceinline__ void storeL(const float x[24], float mx, float4 *p, float *sc) {
    bool live = mx > 1.e-30f;
    float inv = live ? float(unit16) / mx : 0.f;
    *sc = live ? mx * (1.f / float(unit16)) : 0.f;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        float q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = 4*g + j;
            __half2 h = __floats2half2_rn(x[2*k] * inv, x[2*k+1] * inv);
            q[j] = *reinterpret_cast<float *>(&h);
        }
        p[16*g] = make_float4(q[0], q[1], q[2], q[3]);
    }
}

template<int mu, bool plus, int hs>
__device__ __forceinline__ void spread(int i, float re, float im, float scale, float acc[24]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int RM[4][2][2] = {{{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}}};
    const int q = hs ? Q1[mu] : Q0[mu], rm = RM[mu][plus][hs];
    int p = (hs*3+i)*2, l = (q*3+i)*2;
    acc[p] = fmaf(scale, re, acc[p]); acc[p+1] = fmaf(scale, im, acc[p+1]);
    if (rm == 0)      { acc[l] = fmaf(scale, re, acc[l]);  acc[l+1] = fmaf(scale, im, acc[l+1]); }
    else if (rm == 1) { acc[l] = fmaf(-scale, re, acc[l]); acc[l+1] = fmaf(-scale, im, acc[l+1]); }
    else if (rm == 2) { acc[l] = fmaf(-scale, im, acc[l]); acc[l+1] = fmaf(scale, re, acc[l+1]); }
    else              { acc[l] = fmaf(scale, im, acc[l]);  acc[l+1] = fmaf(-scale, re, acc[l+1]); }
}
// Identity link: the projected half-spinor goes straight to the accumulators.
template<int mu, bool plus, int hs>
__device__ __forceinline__ void leg_one(const __half2 s[12], float scale, float acc[24]) {
    __half2 h[3];
    project<mu, plus, hs>(s, h);
    #pragma unroll
    for (int i = 0; i < 3; ++i) { float2 t = __half22float2(h[i]); spread<mu, plus, hs>(i, t.x, t.y, scale, acc); }
}
// Packed link product. A[i*3+c] = (re, re), B[i*3+c] = (-im, im) of link entry (i, c).
template<int mu, bool plus, int hs>
__device__ __forceinline__ void leg_packed(const __half2 A[9], const __half2 B[9], const __half2 s[12], float scale, float acc[24]) {
    __half2 h[3], w[3];
    project<mu, plus, hs>(s, h);
    #pragma unroll
    for (int c = 0; c < 3; ++c) w[c] = swap2(h[c]);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        __half2 v = __hmul2(A[3*i], h[0]);
        v = __hfma2(B[3*i], w[0], v);
        v = __hfma2(A[3*i+1], h[1], v); v = __hfma2(B[3*i+1], w[1], v);
        v = __hfma2(A[3*i+2], h[2], v); v = __hfma2(B[3*i+2], w[2], v);
        float2 t = __half22float2(v);
        spread<mu, plus, hs>(i, t.x, t.y, scale, acc);
    }
}
struct HopL {
    const float4 *links, *packed, *cl;   // packed: [slot][8 directions][5 float4] = 9 A, 9 B, 2 pad
    const int4 *nb;                      // [slot][3]: 8 neighbours, self, flags (bit d: time leg d carries a real link)
};
template<int d, int var>
__device__ __forceinline__ void legsL(const HopL &op, int q, const int n[8], int flags, int r, const float4 *x, const float *xs, float acc[24]) {
    if constexpr (d < 8) {
        __half2 s[12];
        load2(x + 48*n[d] + r, s);
        float scale = __ldg(xs + 16*n[d] + r);
        auto full = [&] {
            if constexpr (var & PACKED) {
                const float4 *P = op.packed + 40*size_t(q) + 5*d;
                __half2 m[20];
                #pragma unroll
                for (int i = 0; i < 5; ++i) { float4 t = __ldg(P + i); m[4*i] = h2(t.x); m[4*i+1] = h2(t.y); m[4*i+2] = h2(t.z); m[4*i+3] = h2(t.w); }
                leg_packed<d/2, d&1, 0>(m, m + 9, s, scale, acc);
                leg_packed<d/2, d&1, 1>(m, m + 9, s, scale, acc);
            } else {
                const float4 *L = op.links + 18*size_t(q);
                __half2 u[9];
                float4 a = __ldg(L + 2*d), b = __ldg(L + 2*d + 1), c = __ldg(L + 16 + d/4);
                u[0] = h2(a.x); u[1] = h2(a.y); u[2] = h2(a.z); u[3] = h2(a.w);
                u[4] = h2(b.x); u[5] = h2(b.y); u[6] = h2(b.z); u[7] = h2(b.w);
                u[8] = h2(d%4 == 0 ? c.x : d%4 == 1 ? c.y : d%4 == 2 ? c.z : c.w);
                leg<d/2, d&1>(u, s, scale, acc);
            }
        };
        if constexpr ((var & TG) && d < 2) {
            if (flags & (1 << d)) full();
            else { leg_one<0, d&1, 0>(s, scale, acc); leg_one<0, d&1, 1>(s, scale, acc); }
        } else full();
        legsL<d+1, var>(op, q, n, flags, r, x, xs, acc);
    }
}
template<int mode, int var, int unit16>
__global__ void hopL(int sites, HopL op, const float4 *__restrict__ x, const float *__restrict__ xs,
                     float4 *__restrict__ y, float *__restrict__ ys, const float4 *b, const float *bs, float a) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites) return;
    float acc[24] = {}, out[24], z[24];
    int4 n0 = __ldg(op.nb + 3*q), n1 = __ldg(op.nb + 3*q + 1), n2 = __ldg(op.nb + 3*q + 2);
    const int n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    int s = n2.x;
    legsL<0, var>(op, q, n, n2.y, r, x, xs, acc);
    clover2(op.cl + 9*q, acc, out);
    if constexpr (mode == MIX) {
        wide2<false>(y + 48*s + r, (1.f-a)*ys[16*s + r], z);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = fmaf(a, out[k], z[k]);
    }
    if constexpr (mode == PLUS) {
        wide2(b + 48*s + r, __ldg(bs + 16*s + r), z);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] += z[k];
    }
    storeL<unit16>(out, top(out), y + 48*s + r, ys + 16*s + r);
}
template<int unit16>
__global__ void packL(int sites, const float *x, float4 *p, float *sc) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, s = tid/16, r = tid%16;
    if (s >= sites) return;
    float a[24];
    #pragma unroll
    for (int k = 0; k < 24; ++k) a[k] = x[(24*s+k)*16+r];
    storeL<unit16>(a, top(a), p + 48*s + r, sc + tid);
}
// Pre-expanded links for the packed product, from the slot table of tables2.
__global__ void expandL(int slots, const float4 *L, float4 *P) {
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= slots) return;
    auto in = reinterpret_cast<const __half2 *>(L + 18*size_t(t));
    auto out = reinterpret_cast<__half2 *>(P + 40*size_t(t));
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 9; ++i) {
            float2 u = __half22float2(in[i < 8 ? 8*k + i : 64 + k]);
            out[20*k + i] = __floats2half2_rn(u.x, u.x);
            out[20*k + 9 + i] = __floats2half2_rn(-u.y, u.y);
        }
        out[20*k + 18] = out[20*k + 19] = __floats2half2_rn(0.f, 0.f);
    }
}

// Half spinors in the lane's own unit: plain conversion.
__global__ void pack3(int sites, const float *x, float4 *p, float *sc) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, s = tid/16, r = tid%16;
    if (s >= sites) return;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        float q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = 4*g + j;
            __half2 h = __floats2half2_rn(x[(24*s+2*k)*16+r], x[(24*s+2*k+1)*16+r]);
            q[j] = *reinterpret_cast<float *>(&h);
        }
        p[48*s + r + 16*g] = make_float4(q[0], q[1], q[2], q[3]);
    }
    sc[tid] = 1.f;
}
__global__ void ones(int n, float *p) { int i = blockIdx.x*blockDim.x + threadIdx.x; if (i < n) p[i] = 1.f; }
