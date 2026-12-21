// Lean half-step for Duet2's tables: every product and sum in packed half2 (two multiply-adds per instruction).
// Spinors: [site][3][16 lanes][4 half2] in one unit per lane for the whole vector, no per-site scale.
// Integer instructions prepare the operands, so the floating-point units of an A100 see about 560 instructions
// per output instead of Duet2's 1,470.
__device__ __forceinline__ __half2 swap2(__half2 v) { return __halves2half2(__high2half(v), __low2half(v)); }
// Spin projection in half2, shared by all legs.
template<int mu, bool plus, int hs>
__device__ __forceinline__ void project(const __half2 s[12], __half2 h[3]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int PM[4][2][2] = {{{0,0},{1,1}}, {{2,2},{3,3}}, {{0,1},{1,0}}, {{2,3},{3,2}}};
    const int q = hs ? Q1[mu] : Q0[mu], pm = PM[mu][plus][hs];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        __half2 a = s[hs*3+c], b = s[q*3+c];
        if (pm == 0) h[c] = __hadd2(a, b);
        else if (pm == 1) h[c] = __hsub2(a, b);
        else h[c] = __hfma2(swap2(b), pm == 2 ? __floats2half2_rn(-1.f, 1.f) : __floats2half2_rn(1.f, -1.f), a);
    }
}
__device__ __forceinline__ unsigned bits2(__half2 v) { return *reinterpret_cast<unsigned *>(&v); }
__device__ __forceinline__ __half2 half2_of(unsigned v) { return *reinterpret_cast<__half2 *>(&v); }
__device__ __forceinline__ __half2 dup_lo(__half2 v) { return half2_of(__byte_perm(bits2(v), 0u, 0x1010)); }   // (x, x)
__device__ __forceinline__ __half2 dup_hi(__half2 v) { return half2_of(__byte_perm(bits2(v), 0u, 0x3232)); }   // (y, y)
__device__ __forceinline__ __half2 rot2(__half2 v) { return half2_of(__byte_perm(bits2(v), 0u, 0x1032) ^ 0x8000u); } // (-y, x) = i * (x + i y)
__device__ __forceinline__ __half2 conj2(__half2 v) { return half2_of(bits2(v) ^ 0x80000000u); }                             // (x, -y)
// w[k], r[k] = link entry and i * entry; the complex product w * h is w (.) (hr, hr) + r (.) (hi, hi).
template<int mu, bool plus, int hs, bool one>
__device__ __forceinline__ void leg3(const __half2 w[9], const __half2 r[9], const __half2 s[12], __half2 out[12]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int RM[4][2][2] = {{{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}}};
    const int q = hs ? Q1[mu] : Q0[mu], rm = RM[mu][plus][hs];
    __half2 h[3], hr[3], hi[3];
    project<mu, plus, hs>(s, h);
    if constexpr (!one) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) { hr[c] = dup_lo(h[c]); hi[c] = dup_hi(h[c]); }
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        __half2 v;
        if constexpr (one) v = h[i];
        else {
            v = __hmul2(w[3*i], hr[0]);
            v = __hfma2(r[3*i], hi[0], v);
            v = __hfma2(w[3*i+1], hr[1], v); v = __hfma2(r[3*i+1], hi[1], v);
            v = __hfma2(w[3*i+2], hr[2], v); v = __hfma2(r[3*i+2], hi[2], v);
        }
        int p = hs*3 + i, l = q*3 + i;
        out[p] = __hadd2(out[p], v);
        if (rm == 0) out[l] = __hadd2(out[l], v);
        else if (rm == 1) out[l] = __hsub2(out[l], v);
        else if (rm == 2) out[l] = __hadd2(out[l], rot2(v));
        else out[l] = __hsub2(out[l], rot2(v));
    }
}
template<int d, bool tg>
__device__ __forceinline__ void legs3(const float4 *L, const int n[8], int flags, int r, const float4 *x, __half2 out[12]) {
    if constexpr (d < 8) {
        __half2 s[12];
        load2(x + 48*n[d] + r, s);
        auto full = [&] {
            __half2 w[9], rw[9];
            float4 a = __ldg(L + 2*d), b = __ldg(L + 2*d + 1), c = __ldg(L + 16 + d/4);
            w[0] = h2(a.x); w[1] = h2(a.y); w[2] = h2(a.z); w[3] = h2(a.w);
            w[4] = h2(b.x); w[5] = h2(b.y); w[6] = h2(b.z); w[7] = h2(b.w);
            w[8] = h2(d%4 == 0 ? c.x : d%4 == 1 ? c.y : d%4 == 2 ? c.z : c.w);
            #pragma unroll
            for (int i = 0; i < 9; ++i) rw[i] = rot2(w[i]);
            leg3<d/2, d&1, 0, false>(w, rw, s, out);
            leg3<d/2, d&1, 1, false>(w, rw, s, out);
        };
        if constexpr (tg && d < 2) {
            if (flags & (1 << d)) full();
            else { leg3<0, d&1, 0, true>(nullptr, nullptr, s, out); leg3<0, d&1, 1, true>(nullptr, nullptr, s, out); }
        } else full();
        legs3<d+1, tg>(L, n, flags, r, x, out);
    }
}
// Stored block: 3 half2 of real diagonals, then 15 complex entries of the upper triangle, times -1/2 (Duet2's table).
__device__ __forceinline__ void clover3(const float4 *p, const __half2 x[12], __half2 y[12]) {
    __half2 m[36];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        float4 q = __ldg(p + i);
        m[4*i] = h2(q.x); m[4*i+1] = h2(q.y); m[4*i+2] = h2(q.z); m[4*i+3] = h2(q.w);
    }
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const __half2 *c = m + 18*b, *v = x + 6*b;
        __half2 vr[6], vi[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) { vr[k] = dup_lo(v[k]); vi[k] = dup_hi(v[k]); }
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            __half2 d = (r&1) ? dup_hi(c[r/2]) : dup_lo(c[r/2]);
            __half2 acc = __hmul2(d, v[r]);
            #pragma unroll
            for (int k = 0; k < 6; ++k) if (k != r) {
                int lo = k < r ? k : r, hi = k < r ? r : k, i = lo*5 - lo*(lo-1)/2 + hi - lo - 1;
                __half2 e = k < r ? conj2(c[3+i]) : c[3+i];
                acc = __hfma2(e, vr[k], acc);
                acc = __hfma2(rot2(e), vi[k], acc);
            }
            y[6*b + r] = acc;
        }
    }
}
template<int mode, bool tg>
__global__ void hop3(int sites, Hop2 op, const float4 *__restrict__ x, float4 *__restrict__ y, const float4 *b, float a) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites) return;
    int4 n0 = __ldg(op.nb + 3*q), n1 = __ldg(op.nb + 3*q + 1), n2 = __ldg(op.nb + 3*q + 2);
    const int n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    int s = n2.x;
    __half2 acc[12], out[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) acc[k] = half2_of(0u);
    legs3<0, tg>(op.links + 18*size_t(q), n, n2.y, r, x, acc);
    clover3(op.cl + 9*q, acc, out);
    if constexpr (mode == MIX) {
        __half2 old[12], wa = __floats2half2_rn(a, a), wb = __floats2half2_rn(1.f-a, 1.f-a);
        load2<false>(y + 48*s + r, old);
        #pragma unroll
        for (int k = 0; k < 12; ++k) out[k] = __hfma2(wa, out[k], __hmul2(wb, old[k]));
    }
    if constexpr (mode == PLUS) {
        __half2 add[12];
        load2(b + 48*s + r, add);
        #pragma unroll
        for (int k = 0; k < 12; ++k) out[k] = __hadd2(out[k], add[k]);
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g)
        y[48*s + r + 16*g] = make_float4(*reinterpret_cast<float *>(&out[4*g]), *reinterpret_cast<float *>(&out[4*g+1]),
                                         *reinterpret_cast<float *>(&out[4*g+2]), *reinterpret_cast<float *>(&out[4*g+3]));
}
struct Unit3 { float u[16]; };
// Last half-step of a correction: x64 += unit * (S + a*Hx), straight into the native FP64 solution (first: assign).
template<bool first>
__global__ void last3(int sites, Hop2 op, const float4 *__restrict__ x, const float4 *__restrict__ S, double *__restrict__ x64, float a, Unit3 unit) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites) return;
    int4 n0 = __ldg(op.nb + 3*q), n1 = __ldg(op.nb + 3*q + 1), n2 = __ldg(op.nb + 3*q + 2);
    const int n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    int s = n2.x;
    __half2 acc[12], out[12], add[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) acc[k] = half2_of(0u);
    legs3<0, false>(op.links + 18*size_t(q), n, 0, r, x, acc);
    clover3(op.cl + 9*q, acc, out);
    load2(S + 48*s + r, add);
    float u = unit.u[r];
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        float2 o = __half22float2(out[k]), z = __half22float2(add[k]);
        double re = double(fmaf(a, o.x, z.x))*u, im = double(fmaf(a, o.y, z.y))*u;
        size_t at = (size_t(s)*24 + 2*k)*16 + r;
        x64[at] = first ? re : x64[at] + re;
        x64[at + 16] = first ? im : x64[at + 16] + im;
    }
}
// Largest per-site scale of a Duet2-format vector per lane, per block of 8 sites; fold3 reduces the blocks.
__device__ __forceinline__ void block_peak(float v, int r, float *out) {
    __shared__ float sh[128];
    sh[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 16) {
        #pragma unroll
        for (int k = 1; k < 8; ++k) v = fmaxf(v, sh[16*k + r]);
        out[16*blockIdx.x + r] = v;
    }
}
__global__ void peak3(int sites, const float *sc, float *out) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x;
    block_peak(tid < 16*sites ? sc[tid] : 0.f, tid%16, out);
}
__global__ void fold3(int rows, const float *in, float *out) {
    float v = 0;
    int r = threadIdx.x%16, j = blockIdx.x*8 + threadIdx.x/16;
    for (int i = j; i < rows; i += gridDim.x*8) v = fmaxf(v, in[16*i + r]);
    block_peak(v, r, out);
}
// Duet2-format vector (half values times a per-site scale) to the lane unit: out = value * scale * inv[lane].
// B3 may be B itself: each thread reads its own three entries with plain loads before it writes them.
__global__ void rescale3(int sites, const float4 *B, const float *__restrict__ Bs, Unit3 inv, float4 *S, float4 *B3) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, s = tid/16, r = tid%16;
    if (s >= sites) return;
    __half2 v[12];
    load2<false>(B + 48*s + r, v);
    float f = Bs[tid]*inv.u[r];
    float4 w[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        float q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 t = __half22float2(v[4*g + j]);
            __half2 o = __floats2half2_rn(t.x*f, t.y*f);
            q[j] = *reinterpret_cast<float *>(&o);
        }
        w[g] = make_float4(q[0], q[1], q[2], q[3]);
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g) { S[48*s + r + 16*g] = w[g]; B3[48*s + r + 16*g] = w[g]; }
}
