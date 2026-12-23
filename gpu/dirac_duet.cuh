// dirac_gpu_solve_duet_f64: "Duet2", the engine of the GPU race of 20 December 2026 (comparisons/em1/final-20261220),
// with the present solver behind it. Included by dirac_gpu.cu.
//
// With K = (A_ee^-1 D_eo)(A_oo^-1 D_oe) the even half of D x = b reads (I - K) x_e = b'. One correction builds
// S = b' + K (a K S + (1 - a) S), `pairs` times over, then adds (1 + a K) S to x_e; b' = A_ee^-1 r_e. It runs in half
// precision, 16 right-hand sides wide. The defect r_e is formed in double precision on the full equation. What this
// does not bring to the tolerance, the present solver finishes.

// ---- half precision: one correction ----
// Links: [slot][18] float4 = 8 directions x 9 half2 (forward, backward, the latter already daggered), boundary signs
// folded in. Clover: [slot][9] float4, the stored block is -0.5 A^-1, so the hop factor costs nothing.
// Spinors: [site][3][16 lanes] float4, largest component scaled to 16384 so half2 projections cannot overflow.
// Slots are sites in processing order; nb[3 slot] = 8 neighbours, the storage site of the slot itself, padding.
struct DuetHop { const float4 *links, *cl; const int4 *nb; };
__device__ __forceinline__ int duet_site(const int4 *nb, int q, int n[8]) {
    int4 n0 = __ldg(nb + 3*q), n1 = __ldg(nb + 3*q + 1);
    n[0] = n0.x; n[1] = n0.y; n[2] = n0.z; n[3] = n0.w; n[4] = n1.x; n[5] = n1.y; n[6] = n1.z; n[7] = n1.w;
    return __ldg(reinterpret_cast<const int *>(nb + 3*q + 2));
}
__device__ __forceinline__ __half2 duet_h2(float f) { return *reinterpret_cast<__half2 *>(&f); }
// fixed: nothing in this launch writes the array. The MIX step reads the site it later overwrites, so it may not use __ldg.
template <bool fixed = true>
__device__ __forceinline__ void duet_load(const float4 *p, __half2 v[12]) {
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        float4 q;
        if constexpr (fixed) q = __ldg(p + 16 * g); else q = p[16 * g];
        v[4*g] = duet_h2(q.x); v[4*g+1] = duet_h2(q.y); v[4*g+2] = duet_h2(q.z); v[4*g+3] = duet_h2(q.w);
    }
}
__device__ __forceinline__ void duet_store(const float x[24], float4 *p, float *sc) {
    float mx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 24; ++k) mx = fmaxf(mx, fabsf(x[k]));
    bool live = mx > 1.e-30f;
    float inv = live ? 16384.f / mx : 0.f;
    *sc = live ? mx / 16384.f : 0.f;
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
template <bool fixed = true>
__device__ __forceinline__ void duet_wide(const float4 *p, float scale, float x[24]) {
    __half2 v[12];
    duet_load<fixed>(p, v);
    #pragma unroll
    for (int k = 0; k < 12; ++k) { float2 t = __half22float2(v[k]); x[2*k] = t.x * scale; x[2*k+1] = t.y * scale; }
}
// One direction: project in half2, multiply in FP32, accumulate with the neighbour's scale folded in.
template <int mu, bool plus>
__device__ __forceinline__ void duet_leg(const __half2 *u, const __half2 s[12], float scale, float acc[24]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int PM[4][2][2] = {{{0,0},{1,1}}, {{2,2},{3,3}}, {{0,1},{1,0}}, {{2,3},{3,2}}};
    constexpr int RM[4][2][2] = {{{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}}};
    float m[18];
    #pragma unroll
    for (int i = 0; i < 9; ++i) { float2 t = __half22float2(u[i]); m[2*i] = t.x; m[2*i+1] = t.y; }
    #pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        const int q = hs ? Q1[mu] : Q0[mu], pm = PM[mu][plus][hs], rm = RM[mu][plus][hs];
        float h[6];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            __half2 a = s[hs*3+c], b = s[q*3+c], r;
            if (pm == 0) r = __hadd2(a, b);
            else if (pm == 1) r = __hsub2(a, b);
            else {
                __half2 w = __halves2half2(__high2half(b), __low2half(b));
                r = __hfma2(w, pm == 2 ? __floats2half2_rn(-1.f, 1.f) : __floats2half2_rn(1.f, -1.f), a);
            }
            float2 t = __half22float2(r);
            h[2*c] = t.x; h[2*c+1] = t.y;
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float *w = m + 6*i;
            float re = w[0]*h[0] - w[1]*h[1] + w[2]*h[2] - w[3]*h[3] + w[4]*h[4] - w[5]*h[5];
            float im = w[0]*h[1] + w[1]*h[0] + w[2]*h[3] + w[3]*h[2] + w[4]*h[5] + w[5]*h[4];
            int p = (hs*3+i)*2, l = (q*3+i)*2;
            // explicit FMAs: sharing scale*re between the two sums would cost a separate multiply and two adds
            acc[p] = fmaf(scale, re, acc[p]); acc[p+1] = fmaf(scale, im, acc[p+1]);
            if (rm == 0)      { acc[l] = fmaf(scale, re, acc[l]);  acc[l+1] = fmaf(scale, im, acc[l+1]); }
            else if (rm == 1) { acc[l] = fmaf(-scale, re, acc[l]); acc[l+1] = fmaf(-scale, im, acc[l+1]); }
            else if (rm == 2) { acc[l] = fmaf(-scale, im, acc[l]); acc[l+1] = fmaf(scale, re, acc[l+1]); }
            else              { acc[l] = fmaf(scale, im, acc[l]);  acc[l+1] = fmaf(-scale, re, acc[l+1]); }
        }
    }
}
__device__ __forceinline__ void duet_clover(const float4 *p, const float x[24], float y[24]) {
    __half2 m[36];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        float4 q = __ldg(p + i);
        m[4*i] = duet_h2(q.x); m[4*i+1] = duet_h2(q.y); m[4*i+2] = duet_h2(q.z); m[4*i+3] = duet_h2(q.w);
    }
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const __half2 *c = m + 18*b;
        float d[6], u[30];
        #pragma unroll
        for (int i = 0; i < 3; ++i) { float2 t = __half22float2(c[i]); d[2*i] = t.x; d[2*i+1] = t.y; }
        #pragma unroll
        for (int i = 0; i < 15; ++i) { float2 t = __half22float2(c[3+i]); u[2*i] = t.x; u[2*i+1] = t.y; }
        const float *v = x + 12*b;
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            float re = d[r]*v[2*r], im = d[r]*v[2*r+1];
            #pragma unroll
            for (int k = 0; k < 6; ++k) if (k != r) {
                int lo = k < r ? k : r, hi = k < r ? r : k, i = lo*5 - lo*(lo-1)/2 + hi - lo - 1;
                float mr = u[2*i], mi = k < r ? -u[2*i+1] : u[2*i+1];
                re = fmaf(-mi, v[2*k+1], fmaf(mr, v[2*k], re));
                im = fmaf(mi, v[2*k], fmaf(mr, v[2*k+1], im));
            }
            y[12*b+2*r] = re; y[12*b+2*r+1] = im;
        }
    }
}
template <int d>
__device__ __forceinline__ void duet_legs(const float4 *L, const int n[8], int r, const float4 *x, const float *xs, float acc[24]) {
    if constexpr (d < 8) {
        // entries 0..7 of direction d are L[2d], L[2d+1]; the ninth entries of four directions share one float4
        __half2 u[9], s[12];
        float4 a = __ldg(L + 2*d), b = __ldg(L + 2*d + 1), c = __ldg(L + 16 + d/4);
        u[0] = duet_h2(a.x); u[1] = duet_h2(a.y); u[2] = duet_h2(a.z); u[3] = duet_h2(a.w);
        u[4] = duet_h2(b.x); u[5] = duet_h2(b.y); u[6] = duet_h2(b.z); u[7] = duet_h2(b.w);
        u[8] = duet_h2(d%4 == 0 ? c.x : d%4 == 1 ? c.y : d%4 == 2 ? c.z : c.w);
        duet_load(x + 48*n[d] + r, s);
        duet_leg<d/2, d&1>(u, s, __ldg(xs + 16*n[d] + r), acc);
        duet_legs<d+1>(L, n, r, x, xs, acc);
    }
}
// One half-step y = H x; on even sites also MIX y = a Hx + (1-a) y (own old site) or PLUS y = b + Hx.
enum { DUET_PLAIN, DUET_MIX, DUET_PLUS };
template <int mode>
__global__ void duet_hop_k(int sites, DuetHop op, const float4 *__restrict__ x, const float *__restrict__ xs,
                           float4 *__restrict__ y, float *__restrict__ ys, const float4 *b, const float *bs, float a) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites) return;
    int n[8], s = duet_site(op.nb, q, n);
    float acc[24] = {}, out[24], z[24];
    duet_legs<0>(op.links + 18*q, n, r, x, xs, acc);
    duet_clover(op.cl + 9*q, acc, out);
    if constexpr (mode == DUET_MIX) {
        duet_wide<false>(y + 48*s + r, (1.f-a)*ys[16*s + r], z);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] = fmaf(a, out[k], z[k]);
    }
    if constexpr (mode == DUET_PLUS) {
        duet_wide(b + 48*s + r, __ldg(bs + 16*s + r), z);
        #pragma unroll
        for (int k = 0; k < 24; ++k) out[k] += z[k];
    }
    duet_store(out, y + 48*s + r, ys + 16*s + r);
}

// ---- double precision: the right-hand sides of one tile inside an array that holds all of them ----
// Component k of lane r < n at site s is p[s * site + k * comp + lane0 + r]; lanes from n up to 16 are dead.
struct DuetView {
    size_t site, comp; int lane0, n;
    __device__ __forceinline__ size_t at(int s, int k, int r) const { return s*site + k*comp + lane0 + r; }
};
__device__ __forceinline__ void duet_gather(const double *p, DuetView v, int s, int r, double x[24]) {
    #pragma unroll
    for (int k = 0; k < 24; ++k) x[k] = r < v.n ? __ldg(p + v.at(s, k, r)) : 0.0;
}
// Last half-step of a correction: x_e += S + a Hx, straight into the double precision solution.
__global__ void duet_last_k(int sites, DuetHop op, DuetView v, const float4 *__restrict__ x, const float *__restrict__ xs,
                            const float4 *__restrict__ S, const float *__restrict__ Ss, double *__restrict__ xe, float a) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites) return;
    int n[8], s = duet_site(op.nb, q, n);
    float acc[24] = {}, out[24], z[24];
    duet_legs<0>(op.links + 18*q, n, r, x, xs, acc);
    duet_clover(op.cl + 9*q, acc, out);
    duet_wide(S + 48*s + r, __ldg(Ss + 16*s + r), z);
    if (r < v.n) {
        #pragma unroll
        for (int k = 0; k < 24; ++k) xe[v.at(s, k, r)] += fmaf(a, out[k], z[k]);
    }
}
// Third row of a stored two-row link: conj(a x b).
__device__ __forceinline__ void duet_link64(const double *p, double a[18]) {
    #pragma unroll
    for (int i = 0; i < 12; ++i) a[i] = __ldg(p + i);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int j = (i+1)%3, k = (i+2)%3;
        const double *x = a, *y = a + 6;
        a[12+2*i] = fma(x[2*k+1], y[2*j+1], fma(-x[2*k], y[2*j], fma(-x[2*j+1], y[2*k+1], x[2*j]*y[2*k])));
        a[13+2*i] = fma(x[2*k+1], y[2*j], fma(x[2*k], y[2*j+1], fma(-x[2*j+1], y[2*k], -x[2*j]*y[2*k+1])));
    }
}
// acc += c * (projected hop), c carries -1/2 and the boundary sign. The raced engine's hop, not apply_hop_reg.
template <int mu, bool back>
__device__ __forceinline__ void duet_leg64(const double u[18], const double s[24], double c, double acc[24]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int PM[4][2][2] = {{{0,0},{1,1}}, {{2,2},{3,3}}, {{0,1},{1,0}}, {{2,3},{3,2}}};
    constexpr int RM[4][2][2] = {{{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}}};
    #pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        const int q = hs ? Q1[mu] : Q0[mu], pm = PM[mu][back][hs], rm = RM[mu][back][hs];
        double h[6];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            double ar = s[(hs*3+k)*2], ai = s[(hs*3+k)*2+1], br = s[(q*3+k)*2], bi = s[(q*3+k)*2+1];
            h[2*k]   = pm == 0 ? ar + br : pm == 1 ? ar - br : pm == 2 ? ar - bi : ar + bi;
            h[2*k+1] = pm == 0 ? ai + bi : pm == 1 ? ai - bi : pm == 2 ? ai + br : ai - br;
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            double re = 0, im = 0;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                double wr = back ? u[6*k+2*i] : u[6*i+2*k], wi = back ? -u[6*k+2*i+1] : u[6*i+2*k+1];
                re = k ? fma(wr, h[2*k], re) : wr*h[0];
                im = k ? fma(wr, h[2*k+1], im) : wr*h[1];
                re = fma(-wi, h[2*k+1], re);
                im = fma(wi, h[2*k], im);
            }
            int p = (hs*3+i)*2, l = (q*3+i)*2;
            acc[p] = fma(c, re, acc[p]); acc[p+1] = fma(c, im, acc[p+1]);
            if (rm == 0)      { acc[l] = fma(c, re, acc[l]);  acc[l+1] = fma(c, im, acc[l+1]); }
            else if (rm == 1) { acc[l] = fma(-c, re, acc[l]); acc[l+1] = fma(-c, im, acc[l+1]); }
            else if (rm == 2) { acc[l] = fma(-c, im, acc[l]); acc[l+1] = fma(c, re, acc[l+1]); }
            else              { acc[l] = fma(c, im, acc[l]);  acc[l+1] = fma(-c, re, acc[l+1]); }
        }
    }
}
struct DuetF64 { int half_vol; const double *links; const Clover64 *cl, *cl_inv; const Clover32 *cl_inv32; const uint8_t *wrap; };
template <int d>
__device__ __forceinline__ void duet_legs64(const DuetF64 &g, DuetView view, int par, int s, const int n[8], uint8_t w, int r,
                                            const double *x, double acc[24]) {
    if constexpr (d < 8) {
        constexpr int mu = d/2;
        constexpr bool back = d&1;
        double c = (w&4) || (mu==0 && (w & (back ? 16 : 8))) ? 0. : mu==0 && (w & (back ? 2 : 1)) ? .5 : -.5;
        size_t id = back ? size_t(1-par)*g.half_vol + n[d] : size_t(par)*g.half_vol + s;
        double u[18], v[24];
        duet_link64(g.links + (id*4 + mu)*12, u);
        duet_gather(x, view, n[d], r, v);
        duet_leg64<mu, back>(u, v, c, acc);
        duet_legs64<d+1>(g, view, par, s, n, w, r, x, acc);
    }
}
// Sums per block of 8 sites: deterministic, no contended atomics.
__device__ __forceinline__ void duet_block_sum(double v, int r, double *parts) {
    __shared__ double sh[128];
    sh[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 16) {
        #pragma unroll
        for (int k = 1; k < 8; ++k) v += sh[16*k + r];
        parts[16*blockIdx.x + r] = v;
    }
}
__global__ void duet_fold_k(int rows, const double *parts, double *out) {
    double v = 0;
    int r = threadIdx.x%16, j = blockIdx.x*8 + threadIdx.x/16;
    for (int i = j; i < rows; i += gridDim.x*8) v += parts[16*i + r];
    duet_block_sum(v, r, out);
}
enum { DUET_ODD_X, DUET_EVEN_R0, DUET_EVEN_R };
// ODD_X:   y = x_o = f - A_oo^-1 D_oe x            (f = A_oo^-1 b_o)
// EVEN_R0: r = f - D_eo x                          (f = b_e, x = f_odd, x_e = 0)
// EVEN_R:  r = f - A_ee e - D_eo x                 (f = b_e, x = x_o, e = x_e)
// The even modes leave B = A_ee^-1 r in half precision and |r|^2 per lane in parts.
template <int mode>
__global__ void duet_defect_k(DuetF64 g, DuetView view, const int4 *__restrict__ nb, const double *__restrict__ x,
                              const double *__restrict__ f, const double *__restrict__ e, double *__restrict__ y,
                              float4 *__restrict__ B, float *__restrict__ Bs, double *parts) {
    constexpr int par = mode == DUET_ODD_X;
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    double norm = 0;
    if (q < g.half_vol) {
        int n[8], s = duet_site(nb, q, n);
        size_t id = size_t(par)*g.half_vol + s;
        double acc[24] = {}, v[24];
        duet_legs64<0>(g, view, par, s, n, __ldg(g.wrap + id), r, x, acc);
        duet_gather(f, view, s, r, v);
        if constexpr (mode == DUET_ODD_X) {
            double z[24];
            apply_clover_reg(g.cl_inv + id, acc, z);
            if (r < view.n) {
                #pragma unroll
                for (int k = 0; k < 24; ++k) y[view.at(s, k, r)] = v[k] - z[k];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 24; ++k) v[k] -= acc[k];
            if constexpr (mode == DUET_EVEN_R) {
                double u[24], z[24];
                duet_gather(e, view, s, r, u);
                apply_clover_reg(g.cl + id, u, z);
                #pragma unroll
                for (int k = 0; k < 24; ++k) v[k] -= z[k];
            }
            float a[24], z[24];
            #pragma unroll
            for (int k = 0; k < 24; ++k) { norm += v[k]*v[k]; a[k] = (float)v[k]; }
            apply_clover_reg(g.cl_inv32 + id, a, z);
            duet_store(z, B + 48*s + r, Bs + 16*s + r);
        }
    }
    if constexpr (mode != DUET_ODD_X) duet_block_sum(norm, r, parts);
}

// ---- tables and hand-over ----
// Slot tables from the canonical ones. order[par*sites + q] = storage site of slot q.
__global__ void duet_tables_k(int sites, const int *order, const __half *links, const Clover32 *clinv, const int *fwd,
                              const int *bwd, const uint8_t *wraps, float4 *L, float4 *C, int4 *N) {
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= 2*sites) return;
    int par = t/sites, s = order[t], id = par*sites + s;
    uint8_t w = wraps[id];
    auto out = reinterpret_cast<__half2 *>(L + 18*t);
    int n[12] = {};
    for (int mu = 0; mu < 4; ++mu) {
        int f = fwd[4*id+mu], b = bwd[4*id+mu];
        float sf = (w&4) || (mu==0 && (w&8)) ? 0.f : mu==0 && (w&1) ? -1.f : 1.f;
        float sb = (w&4) || (mu==0 && (w&16)) ? 0.f : mu==0 && (w&2) ? -1.f : 1.f;
        float u[18];
        for (int d = 0; d < 2; ++d) {
            if (d) unpack12_h(links + (((1-par)*sites+b)*4+mu)*12, true, sb, u);
            else unpack12_h(links + (id*4+mu)*12, false, sf, u);
            int k = 2*mu + d;
            for (int i = 0; i < 9; ++i) out[i < 8 ? 8*k + i : 64 + k] = __floats2half2_rn(u[2*i], u[2*i+1]);
            n[k] = d ? b : f;
        }
    }
    n[8] = s;
    for (int i = 0; i < 3; ++i) N[3*t+i] = make_int4(n[4*i], n[4*i+1], n[4*i+2], n[4*i+3]);
    auto c = reinterpret_cast<__half2 *>(C + 9*t);
    for (int h = 0; h < 2; ++h) {
        for (int i = 0; i < 3; ++i) c[18*h+i] = __floats2half2_rn(-.5f*clinv[id].d[h][2*i], -.5f*clinv[id].d[h][2*i+1]);
        for (int i = 0; i < 15; ++i) c[18*h+3+i] = __floats2half2_rn(-.5f*clinv[id].u[h][i][0], -.5f*clinv[id].u[h][i][1]);
    }
}
// What happens to a lane after Duet: keep its answer, correct its iterate, or start over.
enum { DUET_DONE, DUET_WARM, DUET_COLD };
struct DuetLanes { char how[32]; };
// b becomes what the present solver still has to solve, x0 the iterate it starts from. dx = D x, lane = element % R.
__global__ void duet_handoff_k(size_t n, int R, DuetLanes l, const double *__restrict__ x, const double *__restrict__ dx,
                               double *__restrict__ b, double *__restrict__ x0) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int how = l.how[i % R];
    x0[i] = how == DUET_COLD ? 0.0 : x[i];
    if (how == DUET_DONE) b[i] = 0.0; else if (how == DUET_WARM) b[i] -= dx[i];
}
__global__ void duet_add_k(size_t n, double *__restrict__ x, const double *__restrict__ x0) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += x0[i];
}

struct Duet {
    float4 *L, *C; int4 *N;     // links, clover and neighbours by slot
    float4 *B; float *Bs;       // half precision right-hand side of one correction
    double *parts;              // block sums
    cudaEvent_t ev0, ev1;
};
static const int DUET_BLOCKS = 2; // sites are processed in this many blocks of z, for locality

static void duet_free_locked(DiracGpuCtx *ctx) {
    Duet *d = ctx->duet;
    if (!d) return;
    cudaFree(d->L); cudaFree(d->C); cudaFree(d->N); cudaFree(d->B); cudaFree(d->Bs); cudaFree(d->parts);
    if (d->ev0) cudaEventDestroy(d->ev0);
    if (d->ev1) cudaEventDestroy(d->ev1);
    free(d); ctx->duet = nullptr;
}

// Builds the tables on the first call; they depend on nothing but the context's links, clover and neighbours. 0 or -2.
static int duet_ensure_locked(DiracGpuCtx *ctx) {
    if (ctx->duet) return 0;
    size_t h = ctx->half_vol, v = 2*h;
    int rc = 0, *order = nullptr, *host = (int*)malloc(v * sizeof(int));
    Duet *d = ctx->duet = (Duet*)calloc(1, sizeof(Duet));
    if (!d || !host) { rc = -2; goto cleanup; }
    CK_CLEAN(cudaMalloc(&d->L, v*18*16)); CK_CLEAN(cudaMalloc(&d->C, v*9*16)); CK_CLEAN(cudaMalloc(&d->N, v*3*16));
    CK_CLEAN(cudaMalloc(&d->B, h*48*16)); CK_CLEAN(cudaMalloc(&d->Bs, h*16*4));
    CK_CLEAN(cudaMalloc(&d->parts, ((h+7)/8 + 8)*16*8));
    CK_CLEAN(cudaEventCreate(&d->ev0)); CK_CLEAN(cudaEventCreate(&d->ev1));
    CK_CLEAN(cudaMalloc(&order, v*sizeof(int)));
    { // Processing order: blocks of z outermost, then the storage order inside a block.
        size_t q[2] = {0, h};
        for (int k = 0; k < DUET_BLOCKS; ++k) for (int t = 0; t < ctx->lt; ++t)
            for (int z = k*ctx->lz/DUET_BLOCKS; z < (k+1)*ctx->lz/DUET_BLOCKS; ++z)
                for (int y = 0; y < ctx->ly; ++y) for (int x = 0; x < ctx->lx; ++x)
                    host[q[(t+x+y+z)&1]++] = (((t*ctx->lz+z)*ctx->ly+y)*ctx->lx+x) >> 1;
    }
    CK_CLEAN(cudaMemcpyAsync(order, host, v*sizeof(int), cudaMemcpyHostToDevice, ctx->stream));
    duet_tables_k<<<(v+255)/256, 256, 0, ctx->stream>>>(h, order, ctx->d_links12_h, ctx->d_cl_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, d->L, d->C, d->N);
    CK_CLEAN(cudaGetLastError());
    CK_CLEAN(cudaStreamSynchronize(ctx->stream));
cleanup:
    if (rc) cudaStreamSynchronize(ctx->stream); // the copy may still read `host`
    free(host); cudaFree(order);
    if (rc) duet_free_locked(ctx);
    return rc;
}

// Values <= 0 are chosen here. The defaults are not tuned to any field. The weight is below those raced for light
// quarks (2.3, 2.625; heavy ones 1.9), so as to diverge later rather than converge fastest.
static DiracDuetPolicy duet_policy(const DiracDuetPolicy *p) {
    DiracDuetPolicy q = {2.0, 20, 0.2};
    if (p && p->a > 0.0) q.a = p->a;
    if (p && p->rate > 0.0) q.rate = p->rate;
    if (p && p->cap > 0) q.cap = p->cap < 1000 ? p->cap : 1000;
    return q;
}

// Corrections for the lanes of one tile: x_e accumulates in ws_xe64, x_o in ws_xo64 (both zero on entry), f = A_oo^-1 b_o
// in ws_bt64, b in ws_be64. bn[r] = |b|^2 of lane r. It gives up without a word: the caller judges the answer. 0 or -2.
static int duet_tile(DiracGpuCtx *ctx, DiracDuetPolicy p, DuetView view, const double *bn, double tol, int limit, int *mv, int *cycles) {
    Duet *d = ctx->duet;
    int h = ctx->half_vol, grid = (int)(((size_t)h*16 + 127)/128), used = 0, rc = 0;
    cudaStream_t st = ctx->stream;
    DuetF64 g = {h, ctx->d_links12_64, ctx->d_cl64, ctx->d_cl64_inv, ctx->d_cl_inv, ctx->d_twrap};
    DuetHop even = {d->L, d->C, d->N}, odd = {d->L + 18*(size_t)h, d->C + 9*(size_t)h, d->N + 3*(size_t)h};
    const int4 *nb_odd = d->N + 3*(size_t)h;
    float4 *S = reinterpret_cast<float4*>(ctx->ws_hx), *T = reinterpret_cast<float4*>(ctx->ws_ht);
    float *Ss = ctx->ws_sx, *Ts = ctx->ws_st, a = (float)p.a;
    double *f = ctx->ws_bt64, *be = ctx->ws_be64, *xe = ctx->ws_xe64, *xo = ctx->ws_xo64, rn[16], blocks[128];
    double last = INFINITY, expected = 0.0;
    const double stop = 0.9 * tol;
    auto total = [&]() -> cudaError_t {
        duet_fold_k<<<8, 128, 0, st>>>(grid, d->parts, d->parts + (size_t)grid*16);
        cudaError_t e = cudaGetLastError();
        if (!e) e = cudaMemcpyAsync(blocks, d->parts + (size_t)grid*16, sizeof(blocks), cudaMemcpyDeviceToHost, st);
        if (!e) e = cudaStreamSynchronize(st);
        for (int r = 0; r < 16; ++r) { rn[r] = 0.0; for (int i = 0; i < 8; ++i) rn[r] += blocks[16*i + r]; }
        return e;
    };
    duet_defect_k<DUET_EVEN_R0><<<grid, 128, 0, st>>>(g, view, d->N, f, be, nullptr, nullptr, d->B, d->Bs, d->parts);
    CK_CLEAN(total());
    for (int cycle = 0; ; ++cycle) {
        double rel = 0.0;
        for (int r = 0; r < view.n; ++r) if (bn[r] > 0.0) {
            double v = sqrt(rn[r] / bn[r]);
            if (!std::isfinite(v)) goto cleanup;
            rel = fmax(rel, v);
        }
        if (cycle && rel <= stop) break;
        // The first correction shows whether the policy suits the operator. Half precision cannot take one correction
        // further than about e^-6.6, so no policy is asked for more; half of what is left is the benefit of the doubt.
        if (cycle == 1 && !(log(last / rel) >= 0.5 * fmin(expected, 6.6))) break;
        if (!(rel < last) || cycle == 20) break; // a short last correction may gain little; no gain at all is a stall
        last = rel;
        double want = !(rel > 0.0) ? 1.0 : stop > 0.0 ? ceil(log(rel / stop) / p.rate) : (double)p.cap;
        int pairs = want >= p.cap ? p.cap : want > 1.0 ? (int)want : 1;
        if (pairs > (limit - used + 1) / 2) pairs = (limit - used + 1) / 2; // 2 pairs - 1 applications
        if (pairs < 1) break;
        if (!cycle) expected = pairs * p.rate;
        int hops = 2*pairs - 1;
        // S = B, then pairs-1 times S = B + K(a K S + (1-a) S), then x_e += (1 + a K) S.
        CK_CLEAN(cudaMemcpyAsync(S, d->B, (size_t)h*768, cudaMemcpyDeviceToDevice, st));
        CK_CLEAN(cudaMemcpyAsync(Ss, d->Bs, (size_t)h*64, cudaMemcpyDeviceToDevice, st));
        for (int i = 0; i < hops - 1; ++i) {
            duet_hop_k<DUET_PLAIN><<<grid, 128, 0, st>>>(h, odd, S, Ss, T, Ts, nullptr, nullptr, a);
            if (i&1) duet_hop_k<DUET_PLUS><<<grid, 128, 0, st>>>(h, even, T, Ts, S, Ss, d->B, d->Bs, a);
            else duet_hop_k<DUET_MIX><<<grid, 128, 0, st>>>(h, even, T, Ts, S, Ss, nullptr, nullptr, a);
        }
        duet_hop_k<DUET_PLAIN><<<grid, 128, 0, st>>>(h, odd, S, Ss, T, Ts, nullptr, nullptr, a);
        duet_last_k<<<grid, 128, 0, st>>>(h, even, view, T, Ts, S, Ss, xe, a);
        used += hops; ++*cycles;
        duet_defect_k<DUET_ODD_X><<<grid, 128, 0, st>>>(g, view, nb_odd, xe, f, nullptr, xo, nullptr, nullptr, nullptr);
        duet_defect_k<DUET_EVEN_R><<<grid, 128, 0, st>>>(g, view, d->N, xo, be, xe, nullptr, d->B, d->Bs, d->parts);
        CK_CLEAN(total());
    }
cleanup:
    *mv += used;
    return rc;
}

// Duet, the acceptance test and the fallback for D x = b, host b into ws_xe64/xo64. The caller holds ctx->mtx, has run
// ensure_full_ws_locked for max(R, 16) lanes with fp16 and duet_ensure_locked, and waits for ctx->stream.
static int duet_solve_locked(DiracGpuCtx *ctx, DiracDuetPolicy p, int R, int prec_mode, double tol, int max_iters, const double *h_be,
                             const double *h_bo, double *max_res, int *matvecs, int *restarts, int *fallbacks) {
    int hv = ctx->half_vol, soa = prec_mode == 2, rt = soa ? 1 : ((R <= 8) ? 8 : (R <= 16 ? 16 : 32)), rc = 0;
    int grd = (int)(((size_t)hv * rt + 127) / 128), grd_red = (hv >= 65536) ? 336 : 84;
    size_t nf = (size_t)hv * 24 * R;
    unsigned gv = (unsigned)((nf + 255) / 256);
    cudaStream_t st = ctx->stream;
    double *be = ctx->ws_be64, *bo = ctx->ws_bo64, *xe = ctx->ws_xe64, *xo = ctx->ws_xo64, *to64 = (double*)ctx->ws_pool;
    double sc[32], unsc[32], bn2[32], rn2[32], mx[32], worst = 0.0;
    auto scale = [&](const double *by, double *x, double *y) { // lane r of x and y times by[r]
        cudaError_t e = cudaMemcpyAsync(ctx->ws_sc, by, R * 8, cudaMemcpyHostToDevice, st);
        f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, soa, x, ctx->ws_sc); f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, soa, y, ctx->ws_sc);
        if (!e) e = cudaGetLastError();
        return e ? e : cudaStreamSynchronize(st); // `by` is the source of the copy
    };
    // The test of acceptance, on the context's own neighbour tables and on x as it will be handed back: scaled to the
    // caller's size and then down again, so that an overflow or lost digits show in the residual.
    auto judge = [&]() -> cudaError_t {
        cudaError_t e = scale(unsc, xe, xo);
        if (!e) e = scale(sc, xe, xo);
        if (e) return e;
        full_resid_locked(ctx, R, rt);
        if ((e = cudaGetLastError()) || (e = cudaMemcpyAsync(rn2, ctx->ws_n2, R * 8, cudaMemcpyDeviceToHost, st))
            || (e = cudaMemcpyAsync(bn2, ctx->ws_red, R * 8, cudaMemcpyDeviceToHost, st))) return e;
        return cudaStreamSynchronize(st);
    };

    auto load = [&]() -> cudaError_t {
        cudaError_t e = cudaMemcpyAsync(be, h_be, nf*8, cudaMemcpyHostToDevice, st);
        return e ? e : cudaMemcpyAsync(bo, h_bo, nf*8, cudaMemcpyHostToDevice, st);
    };

    // Each right-hand side is brought to order one by its own power of two.
    CK_CLEAN(load());
    if (f64_maxabs_locked(ctx, R, rt, be, bo, mx)) return -2;
    CK_CLEAN(cudaMemsetAsync(xe, 0, nf*8, st)); CK_CLEAN(cudaMemsetAsync(xo, 0, nf*8, st));
    for (int r = 0; r < R; ++r) {
        if (!std::isfinite(mx[r])) { if (max_res) *max_res = NAN; return -3; } // zeros, as the present solver answers
        int ex = mx[r] > 0.0 ? std::max(-1023, std::min(1023, ilogb(mx[r]))) : 0;
        sc[r] = ldexp(1.0, -ex); unsc[r] = ldexp(1.0, ex);
    }
    CK_CLEAN(scale(sc, be, bo));
    by_rt(rt, [&](auto tag) { constexpr int RT = decltype(tag)::value;
        apply_cl_inv_t_k<double, Clover64, RT><<<grd, 128, 0, st>>>(hv, R, ctx->d_cl64_inv + hv, bo, ctx->ws_bt64);
        cudaMemsetAsync(ctx->ws_red, 0, R * 8, st);
        f64_norm2_acc_k<RT><<<grd_red, 256, 0, st>>>(hv, R, be, nullptr, ctx->ws_red);
        f64_norm2_acc_k<RT><<<grd_red, 256, 0, st>>>(hv, R, bo, nullptr, ctx->ws_red); });
    CK_CLEAN(cudaGetLastError());
    CK_CLEAN(cudaMemcpyAsync(bn2, ctx->ws_red, R * 8, cudaMemcpyDeviceToHost, st));
    CK_CLEAN(cudaStreamSynchronize(st));

    for (int r0 = 0; r0 < R; r0 += 16) {
        int n = R - r0 < 16 ? R - r0 : 16;
        DuetView view = {soa ? 1 : 24 * (size_t)R, soa ? (size_t)hv : (size_t)R, r0, n};
        bool any = false;
        for (int r = r0; r < r0 + n; ++r) any = any || bn2[r] > 0.0;
        if (any && duet_tile(ctx, p, view, bn2 + r0, tol, max_iters, matvecs, restarts)) return -2;
    }

    CK_CLEAN(judge());
    {
        DuetLanes lanes = {};
        double loosest = 0.0; // the largest residual the present solver starts from, relative to b
        for (int r = 0; r < R; ++r) {
            double rel = bn2[r] > 0.0 ? sqrt(rn2[r] / bn2[r]) : (rn2[r] == 0.0 ? 0.0 : INFINITY);
            lanes.how[r] = rel <= tol ? DUET_DONE : rel < 1.0 ? DUET_WARM : DUET_COLD;
            if (rel <= tol) continue;
            ++*fallbacks;
            loosest = fmax(loosest, rel < 1.0 ? rel : 1.0);
        }
        if (*fallbacks) {
            // The stream solver's staging buffer holds the iterate. Without it every lane is solved again from zero.
            size_t nb = (size_t)hv * 24 * ctx->ws_R * 8;
            if (!ctx->ws_stage64 && cudaMalloc(&ctx->ws_stage64, 2 * nb) != cudaSuccess) { ctx->ws_stage64 = nullptr; (void)cudaGetLastError(); }
            double *x0 = ctx->ws_stage64;
            if (x0) {
                duet_handoff_k<<<gv, 256, 0, st>>>(nf, R, lanes, xe, ctx->ws_r64, be, x0);
                duet_handoff_k<<<gv, 256, 0, st>>>(nf, R, lanes, xo, to64, bo, x0 + nf);
                CK_CLEAN(cudaGetLastError());
            }
            int lm = 0, lr = 0;
            int f = solve_full_dev_locked(ctx, R, prec_mode, x0 ? tol / loosest : tol, max_iters, nullptr, &lm, &lr, nullptr);
            if (f == -1 || f == -2) return -2;
            *matvecs += lm; *restarts += lr;
            if (x0) { duet_add_k<<<gv, 256, 0, st>>>(nf, xe, x0); duet_add_k<<<gv, 256, 0, st>>>(nf, xo, x0 + nf); }
            CK_CLEAN(cudaGetLastError());
            CK_CLEAN(load()); // ws_be64/bo64 hold what the fallback was asked to solve
            CK_CLEAN(scale(sc, be, bo));
            CK_CLEAN(judge());
        }
    }
    rc = full_status(R, rn2, bn2, tol, &worst);
    if (max_res) *max_res = worst;
    CK_CLEAN(scale(unsc, xe, xo));
cleanup:
    return rc;
}

int dirac_gpu_solve_duet_f64(DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, const double *h_be64, const double *h_bo64,
                             double *h_xe64, double *h_xo64, double *out_max_res, int *out_matvecs, int *out_restarts, double *out_gpu_ms,
                             const DiracDuetPolicy *policy, int *out_fallbacks) {
    if (!ctx || !h_be64 || !h_bo64 || !h_xe64 || !h_xo64 || !solve_args_ok(R, prec_mode, tol, max_iters)) return -1;
    if (policy && (!std::isfinite(policy->a) || !std::isfinite(policy->rate))) return -1;
    if (!on_device(ctx)) return BISMUTH_GPU_WRONG_DEVICE;
    int rc = 0, matvecs = 0, restarts = 0, fallbacks = 0;
    size_t nb = (size_t)ctx->half_vol * 24 * R * 8;
    float ms = 0.0f;
    std::lock_guard<std::mutex> lk(ctx->mtx);
    (void)cudaGetLastError();
    CK_CLEAN(ensure_full_ws_locked(ctx, R > 16 ? R : 16, true, false)); // the half precision kernels are 16 wide
    if ((rc = duet_ensure_locked(ctx))) goto cleanup;
    CK_CLEAN(cudaEventRecord(ctx->duet->ev0, ctx->stream));
    rc = duet_solve_locked(ctx, duet_policy(policy), R, prec_mode, tol, max_iters, h_be64, h_bo64, out_max_res, &matvecs, &restarts, &fallbacks);
    if (rc == 0 || rc == 1 || rc == -3) {
        CK_CLEAN(cudaEventRecord(ctx->duet->ev1, ctx->stream));
        CK_CLEAN(cudaEventSynchronize(ctx->duet->ev1));
        CK_CLEAN(cudaEventElapsedTime(&ms, ctx->duet->ev0, ctx->duet->ev1));
        CK_CLEAN(cudaMemcpyAsync(h_xe64, ctx->ws_xe64, nb, cudaMemcpyDeviceToHost, ctx->stream));
        CK_CLEAN(cudaMemcpyAsync(h_xo64, ctx->ws_xo64, nb, cudaMemcpyDeviceToHost, ctx->stream));
    }
    if (out_matvecs) *out_matvecs = matvecs;
    if (out_restarts) *out_restarts = restarts;
    if (out_gpu_ms) *out_gpu_ms = (double)ms;
    if (out_fallbacks) *out_fallbacks = fallbacks;
cleanup: return (cudaStreamSynchronize(ctx->stream) != cudaSuccess) ? -2 : rc; // no copy outlives the call
}
