// Comet: block fixed-point complex spinors, private to one correction.
// Links: [slot][18] float4 = 8 directions x 9 half2 (see legs2); forward then backward, backward already
// daggered, boundary signs folded in. Clover: [slot][72] half, the stored block is -0.5 * A^-1, so the hop
// factor costs nothing. Spinors: [site][3][16 lanes][8 biased bytes], scaled independently per site and lane.
// Slots are sites in processing order; `self` maps a slot to its storage site.
struct Hop2 {
    const float4 *links, *cl;
    const int4 *nb; // [slot][3] : 8 neighbours, self, pad
};
__device__ __forceinline__ __half2 h2(float f) { return *reinterpret_cast<__half2 *>(&f); }
// fixed: nothing in this launch writes the array. The MIX step reads the site it later overwrites, so it may
// not use __ldg.
template <bool fixed = true> __device__ __forceinline__ void load2(const uint2 *p, __half2 v[12]) {
    // 24 biased bytes/lane, three uint2 planes, 16 lanes each.
    const auto *z = p;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        uint2 t;
        if constexpr (fixed)
            t = __ldg(z + 16 * k);
        else
            t = z[16 * k];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            // Half 0x6400 + c is the exact integer 1024+c.
            unsigned b = __byte_perm(j < 2 ? t.x : t.y, 0x64646464u, j & 1 ? 0x4342 : 0x4140);
            v[4 * k + j] = __hsub2(h2(__uint_as_float(b)), __float2half2_rn(1152.f));
        }
    }
}
__device__ __forceinline__ void store2(const float x[24], float mx, float unit, uint2 *p, float *sc) {
    bool live = mx > 1.e-30f;
    // Round to the nearest integer in [-127,127]. The low byte of
    // (1.5 * 2^23 + 128) + x*inv is exactly the biased code.
    float inv = live ? 127.f / mx : 0.f;
    *sc = live ? mx * (unit / 127.f) : 0.f;
    auto *z = p;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        unsigned q[8];
#pragma unroll
        for (int j = 0; j < 8; j++)
            q[j] = __float_as_uint(fmaf(x[8 * k + j], inv, 12583040.f));
#pragma unroll
        for (int j = 0; j < 4; j++)
            q[j] = __byte_perm(q[2 * j], q[2 * j + 1], 0x4040);
        z[k * 16] = make_uint2(__byte_perm(q[0], q[1], 0x5410), __byte_perm(q[2], q[3], 0x5410));
    }
}
__device__ __forceinline__ float top(const float x[24]) {
    float m = 0;
#pragma unroll
    for (int k = 0; k < 24; ++k)
        m = fmaxf(m, fabsf(x[k]));
    return m;
}
// One direction: project in half2, multiply in half2, accumulate with the neighbour's scale folded in.
template <int mu, bool plus>
__device__ __forceinline__ void leg(const __half2 *u, const __half2 s[12], float scale, float acc[24]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int PM[4][2][2] = {{{0, 0}, {1, 1}}, {{2, 2}, {3, 3}}, {{0, 1}, {1, 0}}, {{2, 3}, {3, 2}}};
    constexpr int RM[4][2][2] = {{{0, 0}, {1, 1}}, {{3, 3}, {2, 2}}, {{0, 1}, {1, 0}}, {{3, 2}, {2, 3}}};

#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        const int q = hs ? Q1[mu] : Q0[mu], pm = PM[mu][plus][hs], rm = RM[mu][plus][hs];
        __half2 h[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            __half2 a = s[hs * 3 + c], b = s[q * 3 + c], r;
            if (pm == 0)
                r = __hadd2(a, b);
            else if (pm == 1)
                r = __hsub2(a, b);
            else {
                __half2 w = __halves2half2(__high2half(b), __low2half(b));
                r = __hfma2(w, pm == 2 ? __floats2half2_rn(-1.f, 1.f) : __floats2half2_rn(1.f, -1.f), a);
            }
            h[c] = r;
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            __half2 e = {}, o = {};
#pragma unroll
            for (int j = 0; j < 3; j++) {
                __half2 w = u[3 * i + j];
                e = __hfma2(w, __low2half2(h[j]), e);
                o = __hfma2(w, __high2half2(h[j]), o);
            }
            float2 l0 = __half22float2(e), l1 = __half22float2(o);
            float re = l0.x - l1.y, im = l0.y + l1.x;
            int p = (hs * 3 + i) * 2, l = (q * 3 + i) * 2;
            // explicit FMAs: sharing scale*re between the two sums would cost a separate multiply and two
            // adds
            acc[p] = fmaf(scale, re, acc[p]);
            acc[p + 1] = fmaf(scale, im, acc[p + 1]);
            if (rm == 0) {
                acc[l] = fmaf(scale, re, acc[l]);
                acc[l + 1] = fmaf(scale, im, acc[l + 1]);
            } else if (rm == 1) {
                acc[l] = fmaf(-scale, re, acc[l]);
                acc[l + 1] = fmaf(-scale, im, acc[l + 1]);
            } else if (rm == 2) {
                acc[l] = fmaf(-scale, im, acc[l]);
                acc[l + 1] = fmaf(scale, re, acc[l + 1]);
            } else {
                acc[l] = fmaf(scale, im, acc[l]);
                acc[l + 1] = fmaf(-scale, re, acc[l + 1]);
            }
        }
    }
}
__device__ __forceinline__ void clover2(const float4 *p, const float x[24], float y[24]) {
    __half2 m[36];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        float4 q = __ldg(p + i);
        m[4 * i] = h2(q.x);
        m[4 * i + 1] = h2(q.y);
        m[4 * i + 2] = h2(q.z);
        m[4 * i + 3] = h2(q.w);
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const __half2 *c = m + 18 * b;
        float d[6], u[30];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            float2 t = __half22float2(c[i]);
            d[2 * i] = t.x;
            d[2 * i + 1] = t.y;
        }
#pragma unroll
        for (int i = 0; i < 15; ++i) {
            float2 t = __half22float2(c[3 + i]);
            u[2 * i] = t.x;
            u[2 * i + 1] = t.y;
        }
        const float *v = x + 12 * b;
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            float re = d[r] * v[2 * r], im = d[r] * v[2 * r + 1];
#pragma unroll
            for (int k = 0; k < 6; ++k)
                if (k != r) {
                    int lo = k < r ? k : r, hi = k < r ? r : k, i = lo * 5 - lo * (lo - 1) / 2 + hi - lo - 1;
                    float mr = u[2 * i], mi = k < r ? -u[2 * i + 1] : u[2 * i + 1];
                    re = fmaf(-mi, v[2 * k + 1], fmaf(mr, v[2 * k], re));
                    im = fmaf(mi, v[2 * k], fmaf(mr, v[2 * k + 1], im));
                }
            y[12 * b + 2 * r] = re;
            y[12 * b + 2 * r + 1] = im;
        }
    }
}
template <int d>
__device__ __forceinline__ void legs2(const float4 *L, const int n[8], int r, const uint2 *x, const float *xs,
                                      float acc[24]) {
    if constexpr (d < 8) {
        // entries 0..7 of direction d are L[2d], L[2d+1]; the ninth entries of four directions share one
        // float4
        __half2 u[9], s[12];
        float4 a = __ldg(L + 2 * d), b = __ldg(L + 2 * d + 1), c = __ldg(L + 16 + d / 4);
        u[0] = h2(a.x);
        u[1] = h2(a.y);
        u[2] = h2(a.z);
        u[3] = h2(a.w);
        u[4] = h2(b.x);
        u[5] = h2(b.y);
        u[6] = h2(b.z);
        u[7] = h2(b.w);
        u[8] = h2(d % 4 == 0 ? c.x : d % 4 == 1 ? c.y : d % 4 == 2 ? c.z : c.w);
        load2(x + 48 * n[d] + r, s);
        leg<d / 2, d & 1>(u, s, __ldg(xs + 16 * n[d] + r), acc);
        legs2<d + 1>(L, n, r, x, xs, acc);
    }
}
__device__ __forceinline__ int hop2_site(const Hop2 &op, int q, int r, const uint2 *x, const float *xs,
                                         float acc[24]) {
    int4 n0 = __ldg(op.nb + 3 * q), n1 = __ldg(op.nb + 3 * q + 1);
    const int n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    legs2<0>(op.links + 18 * q, n, r, x, xs, acc);
    return __ldg(reinterpret_cast<const int *>(op.nb + 3 * q + 2));
}
template <bool fixed = true> __device__ __forceinline__ void wide2(const uint2 *p, float scale, float x[24]) {
    __half2 v[12];
    load2<fixed>(p, v);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        float2 t = __half22float2(v[k]);
        x[2 * k] = t.x * scale;
        x[2 * k + 1] = t.y * scale;
    }
}
// One half-step y = H x, plus on even sites: MIX y = a*Hx + (1-a)*y (own old site), PLUS y = b + Hx.
enum { PLAIN, MIX, PLUS };
template <int mode>
__global__ void hop2(int sites, Hop2 op, const uint2 *__restrict__ x, const float *__restrict__ xs,
                     uint2 *__restrict__ y, float *__restrict__ ys, const uint2 *b, const float *bs, float a,
                     unsigned long long active = ~0ull, int slice = 1) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, q = tid / 16, r = tid % 16;
    if (q >= sites)
        return;
    if (active != ~0ull) {
        int site = __ldg(reinterpret_cast<const int *>(op.nb + 3 * q + 2));
        if (!((active >> (site / slice)) & 1))
            return;
    }
    float acc[24] = {}, out[24], z[24];
    int s = hop2_site(op, q, r, x, xs, acc);
    clover2(op.cl + 9 * q, acc, out);
    if constexpr (mode == MIX) {
        wide2<false>(y + 48 * s + r, (1.f - a) * ys[16 * s + r], z);
#pragma unroll
        for (int k = 0; k < 24; ++k)
            out[k] = fmaf(a, out[k], z[k]);
    }
    if constexpr (mode == PLUS) {
        wide2(b + 48 * s + r, __ldg(bs + 16 * s + r), z);
#pragma unroll
        for (int k = 0; k < 24; ++k)
            out[k] += z[k];
    }
    store2(out, top(out), 1.f, y + 48 * s + r, ys + 16 * s + r);
}
// Last half-step of a correction: x64 += S + a*Hx, straight into the native FP64 solution (first: assign).
template <bool first>
__global__ void last2(int sites, Hop2 op, const uint2 *__restrict__ x, const float *__restrict__ xs,
                      const uint2 *__restrict__ S, const float *__restrict__ Ss, double *__restrict__ x64,
                      float a, float *delta = nullptr) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, q = tid / 16, r = tid % 16;
    if (q >= sites)
        return;
    float acc[24] = {}, out[24], z[24];
    int s = hop2_site(op, q, r, x, xs, acc);
    clover2(op.cl + 9 * q, acc, out);
    wide2(S + 48 * s + r, __ldg(Ss + 16 * s + r), z);
#pragma unroll
    for (int k = 0; k < 24; ++k) {
        float v = fmaf(a, out[k], z[k]);
        if (delta)
            delta[(24 * s + k) * 16 + r] = v;
        x64[(size_t(s) * 24 + k) * 16 + r] = first ? v : x64[(size_t(s) * 24 + k) * 16 + r] + v;
    }
}

// Slot tables from the canonical ones. order[par*sites + q] = storage site of slot q.
__global__ void tables2(int sites, const int *order, const __half *links, const Clover32 *clinv,
                        const int *fwd, const int *bwd, const uint8_t *wraps, float4 *L, float4 *C, int4 *N) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 2 * sites)
        return;
    int par = t / sites, s = order[t], id = par * sites + s;
    uint8_t w = wraps[id];
    auto out = reinterpret_cast<__half2 *>(L + 18 * t);
    int n[12] = {};
    for (int mu = 0; mu < 4; ++mu) {
        int f = fwd[4 * id + mu], b = bwd[4 * id + mu];
        float sf = (w & 4) || (mu == 0 && (w & 8)) ? 0.f : mu == 0 && (w & 1) ? -1.f : 1.f;
        float sb = (w & 4) || (mu == 0 && (w & 16)) ? 0.f : mu == 0 && (w & 2) ? -1.f : 1.f;
        float u[18];
        for (int d = 0; d < 2; ++d) {
            if (d)
                unpack12_h(links + (((1 - par) * sites + b) * 4 + mu) * 12, true, sb, u);
            else
                unpack12_h(links + (id * 4 + mu) * 12, false, sf, u);
            int k = 2 * mu + d;
            for (int i = 0; i < 9; ++i)
                out[i < 8 ? 8 * k + i : 64 + k] = __floats2half2_rn(u[2 * i], u[2 * i + 1]);
            n[k] = d ? b : f;
        }
    }
    n[8] = s;
    for (int i = 0; i < 3; ++i)
        N[3 * t + i] = make_int4(n[4 * i], n[4 * i + 1], n[4 * i + 2], n[4 * i + 3]);
    auto c = reinterpret_cast<__half2 *>(C + 9 * t);
    for (int h = 0; h < 2; ++h) {
        for (int i = 0; i < 3; ++i)
            c[18 * h + i] = __floats2half2_rn(-.5f * clinv[id].d[h][2 * i], -.5f * clinv[id].d[h][2 * i + 1]);
        for (int i = 0; i < 15; ++i)
            c[18 * h + 3 + i] = __floats2half2_rn(-.5f * clinv[id].u[h][i][0], -.5f * clinv[id].u[h][i][1]);
    }
}
