// Lean 8-bit half-step: Comet's storage with the arithmetic of the lean step. Include after Comet's duet2.cuh.
// Storage is Comet's, unchanged: [site][3][16 lanes][8 biased bytes] and one float scale per site and lane, so
// hop8 takes hop2's arguments and gives hop2's meaning, and Comet's solver needs no change.
// Arithmetic: every product and sum in packed half2 (two multiply-adds per instruction).
//   - Unit: each output works in the next power of two at or above the largest scale it reads (its eight
//     neighbours, and its own old value or right-hand side). All scales then enter as factors <= 1 (times the
//     weight a in MIX), so a sum is bounded by about 13,000 before the clover block and cannot reach 65504 for a
//     clover block with row sums below 3.5 (the fields used here are below 1).
//   - The neighbour's scale rides on the accumulating multiply-add, so it costs no instruction of its own.
//   - The bias of the stored bytes is removed by the spin projection itself: a - b is a difference of two halves
//     1024 + byte, and a + b the same after the bytes of b are replaced by 256 - byte with integer instructions.
//   - Rounding to bytes is one half2 multiply-add: 1152 + x*inv is the half 0x6400 + byte.
// An output whose largest component is below 1/128 of one input step is stored as zero (byte 128, scale 0).
__device__ __forceinline__ unsigned bits8(__half2 v) { return *reinterpret_cast<unsigned *>(&v); }
__device__ __forceinline__ __half2 half8(unsigned v) { return *reinterpret_cast<__half2 *>(&v); }
__device__ __forceinline__ __half2 swap8(__half2 v) { return half8(__byte_perm(bits8(v), 0u, 0x1032)); } // (y, x)
// Halves 1024 + byte of component k (0..11) of a spinor held as six words; swapped: (imaginary, real).
// e is 0x64646464 held in a register (see hop8), so the byte selector stays an immediate.
__device__ __forceinline__ __half2 code8(const unsigned w[6], int k, unsigned e, bool swapped = false) {
    return half8(__byte_perm(w[k/2], e, k&1 ? (swapped ? 0x4243 : 0x4342) : (swapped ? 0x4041 : 0x4140)));
}
template <bool fixed = true> __device__ __forceinline__ void words8(const uint2 *p, unsigned w[6]) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        uint2 t;
        if constexpr (fixed)
            t = __ldg(p + 16*k);
        else
            t = p[16*k];
        w[2*k] = t.x;
        w[2*k + 1] = t.y;
    }
}
// Bytes of lower word (3..5) that the projection in direction (mu, plus) adds and so must be read negated.
// Projection types: 0 a+b, 1 a-b, 2 a + (-b.im, b.re), 3 a + (b.im, -b.re).
__host__ __device__ constexpr unsigned mask8(int mu, bool plus, int word) {
    constexpr int Q0[4] = {2, 3, 3, 2};
    constexpr int PM[4][2][2] = {{{0, 0}, {1, 1}}, {{2, 2}, {3, 3}}, {{0, 1}, {1, 0}}, {{2, 3}, {3, 2}}};
    unsigned m = 0;
    for (int j = 0; j < 2; ++j) {
        int k = 2*word + j, pm = PM[mu][plus][Q0[mu] == k/3 ? 0 : 1];
        if (pm == 0 || pm == 2)
            m |= 0xFFu << (16*j);
        if (pm == 0 || pm == 3)
            m |= 0xFFu << (16*j + 8);
    }
    return m;
}
// Bytes under m become 256 - byte. Stored bytes are 1..255, so no byte carries into the next.
__device__ __forceinline__ unsigned negate8(unsigned w, unsigned m) {
    return m == 0 ? w : m == 0xFFFFFFFFu ? 0x01010100u - w : (w ^ m) + (m & 0x01010101u);
}
// One direction. w, sw: link entries and the same with real and imaginary part swapped. s2: (s, s) in half2 bits,
// s = the neighbour's scale in the output's unit.
template <int mu, bool plus>
__device__ __forceinline__ void leg8(const __half2 w[9], const __half2 sw[9], const unsigned c[6], unsigned s2,
                                     unsigned e, __half2 out[12]) {
    constexpr unsigned m3 = mask8(mu, plus, 3), m4 = mask8(mu, plus, 4), m5 = mask8(mu, plus, 5);
    const unsigned lo[6] = {0, 0, 0, negate8(c[3], m3), negate8(c[4], m4), negate8(c[5], m5)};
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int PM[4][2][2] = {{{0, 0}, {1, 1}}, {{2, 2}, {3, 3}}, {{0, 1}, {1, 0}}, {{2, 3}, {3, 2}}};
    constexpr int RM[4][2][2] = {{{0, 0}, {1, 1}}, {{3, 3}, {2, 2}}, {{0, 1}, {1, 0}}, {{3, 2}, {2, 3}}};
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        const int q = hs ? Q1[mu] : Q0[mu], pm = PM[mu][plus][hs], rm = RM[mu][plus][hs];
        __half2 hr[3], hj[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            __half2 h = __hsub2(code8(c, hs*3 + k, e), code8(lo, q*3 + k, e, pm >= 2));
            hr[k] = half8(__byte_perm(bits8(h), 0u, 0x1010));           // (re, re)
            hj[k] = half8(__byte_perm(bits8(h), 0u, 0x3232) ^ 0x8000u); // (-im, im)
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            __half2 v = __hmul2(w[3*i], hr[0]);
            v = __hfma2(sw[3*i], hj[0], v);
            v = __hfma2(w[3*i + 1], hr[1], v);
            v = __hfma2(sw[3*i + 1], hj[1], v);
            v = __hfma2(w[3*i + 2], hr[2], v);
            v = __hfma2(sw[3*i + 2], hj[2], v);
            int p = hs*3 + i, l = q*3 + i;
            out[p] = __hfma2(v, half8(s2), out[p]);
            if (rm == 0)
                out[l] = __hfma2(v, half8(s2), out[l]);
            else if (rm == 1)
                out[l] = __hfma2(v, half8(s2 ^ 0x80008000u), out[l]);
            else if (rm == 2) // + i v
                out[l] = __hfma2(swap8(v), half8(s2 ^ 0x00008000u), out[l]);
            else // - i v
                out[l] = __hfma2(swap8(v), half8(s2 ^ 0x80000000u), out[l]);
        }
    }
}
template <int d>
__device__ __forceinline__ void legs8(const float4 *L, const int n[8], const float sc[8], float f, int r,
                                      const uint2 *x, unsigned e, __half2 out[12]) {
    if constexpr (d < 8) {
        __half2 w[9], sw[9];
        float4 a = __ldg(L + 2*d), b = __ldg(L + 2*d + 1), c = __ldg(L + 16 + d/4);
        w[0] = h2(a.x);
        w[1] = h2(a.y);
        w[2] = h2(a.z);
        w[3] = h2(a.w);
        w[4] = h2(b.x);
        w[5] = h2(b.y);
        w[6] = h2(b.z);
        w[7] = h2(b.w);
        w[8] = h2(d%4 == 0 ? c.x : d%4 == 1 ? c.y : d%4 == 2 ? c.z : c.w);
#pragma unroll
        for (int i = 0; i < 9; ++i)
            sw[i] = swap8(w[i]);
        unsigned cw[6];
        words8(x + 48*n[d] + r, cw);
        leg8<d/2, d&1>(w, sw, cw, bits8(__float2half2_rn(sc[d]*f)), e, out);
        legs8<d + 1>(L, n, sc, f, r, x, e, out);
    }
}
// Stored block: 3 half2 of real diagonals, then 15 complex entries of the upper triangle, times -1/2.
__device__ __forceinline__ void clover8(const float4 *p, const __half2 x[12], __half2 y[12]) {
    __half2 m[36];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        float4 q = __ldg(p + i);
        m[4*i] = h2(q.x);
        m[4*i + 1] = h2(q.y);
        m[4*i + 2] = h2(q.z);
        m[4*i + 3] = h2(q.w);
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const __half2 *c = m + 18*b, *v = x + 6*b;
        __half2 vr[6], vq[6], vi[6], vj[6], sw[15];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            unsigned lo = __byte_perm(bits8(v[k]), 0u, 0x1010), hi = __byte_perm(bits8(v[k]), 0u, 0x3232);
            vr[k] = half8(lo);                // (re, re)
            vq[k] = half8(lo ^ 0x80000000u);  // (re, -re)
            vi[k] = half8(hi);                // (im, im)
            vj[k] = half8(hi ^ 0x8000u);      // (-im, im)
        }
#pragma unroll
        for (int i = 0; i < 15; ++i)
            sw[i] = swap8(c[3 + i]);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            unsigned d = __byte_perm(bits8(c[r/2]), 0u, r&1 ? 0x3232 : 0x1010);
            __half2 acc = __hmul2(half8(d), v[r]);
#pragma unroll
            for (int k = 0; k < 6; ++k)
                if (k != r) {
                    int lo = k < r ? k : r, hi = k < r ? r : k, i = lo*5 - lo*(lo - 1)/2 + hi - lo - 1;
                    // k > r: entry e times v. k < r: conj(e) times v.
                    acc = __hfma2(c[3 + i], k > r ? vr[k] : vq[k], acc);
                    acc = __hfma2(sw[i], k > r ? vj[k] : vi[k], acc);
                }
            y[6*b + r] = acc;
        }
    }
}
// y = H x, plus on even sites: MIX y = a*Hx + (1-a)*y (own old site), PLUS y = b + Hx. Arguments as hop2.
template <int mode>
__global__ void hop8(int sites, Hop2 op, const uint2 *__restrict__ x, const float *__restrict__ xs,
                     uint2 *__restrict__ y, float *__restrict__ ys, const uint2 *b, const float *bs, float a,
                     unsigned long long active = ~0ull, int slice = 1) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites)
        return;
    int s = __ldg(reinterpret_cast<const int *>(op.nb + 3*q + 2));
    if (active != ~0ull && !((active >> (s/slice)) & 1))
        return;
    int4 n0 = __ldg(op.nb + 3*q), n1 = __ldg(op.nb + 3*q + 1);
    const int n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    float sc[8], mx = 0, own = 0;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        sc[d] = __ldg(xs + 16*n[d] + r);
        mx = fmaxf(mx, sc[d]);
    }
    if constexpr (mode == MIX)
        own = ys[16*s + r];
    if constexpr (mode == PLUS)
        own = __ldg(bs + 16*s + r);
    if constexpr (mode != PLAIN)
        mx = fmaxf(mx, own);
    // unit = next power of two at or above mx; inv = 1/unit. mx = 0 gives unit 0 and a finite inv.
    unsigned ub = (__float_as_uint(mx) + 0x007FFFFFu) & 0x7F800000u;
    float unit = __uint_as_float(ub), inv = __uint_as_float(0x7F000000u - ub);
    // 0x64646464, written so that the compiler keeps it in a register: slice is never negative.
    const unsigned e = 0x64646464u ^ (unsigned(slice) >> 31);
    __half2 acc[12], out[12];
#pragma unroll
    for (int k = 0; k < 12; ++k)
        acc[k] = half8(0u);
    legs8<0>(op.links + 18*size_t(q), n, sc, mode == MIX ? a*inv : inv, r, x, e, acc);
    clover8(op.cl + 9*q, acc, out);
    if constexpr (mode != PLAIN) {
        unsigned w[6];
        if constexpr (mode == MIX)
            words8<false>(y + 48*s + r, w);
        else
            words8(b + 48*s + r, w);
        __half2 f = __float2half2_rn(mode == MIX ? (1.f - a)*own*inv : own*inv), bias = __float2half2_rn(1152.f);
#pragma unroll
        for (int k = 0; k < 12; ++k)
            out[k] = __hfma2(__hsub2(code8(w, k, e), bias), f, out[k]);
    }
    __half2 m = __habs2(out[0]);
#pragma unroll
    for (int k = 1; k < 12; ++k)
        m = __hmax2(m, __habs2(out[k]));
    m = __hmax2(m, swap8(m));
    float peak = __half2float(__low2half(m));
    bool live = peak >= 0.0078125f;
    ys[16*s + r] = live ? peak*unit*(1.f/127.f) : 0.f;
    __half2 iq = __float2half2_rn(live ? 127.f/peak : 0.f), k2 = __float2half2_rn(1152.f);
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        unsigned c[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            c[j] = bits8(__hfma2(out[4*g + j], iq, k2));
        y[48*s + r + 16*g] = make_uint2(__byte_perm(c[0], c[1], 0x6420), __byte_perm(c[2], c[3], 0x6420));
    }
}
