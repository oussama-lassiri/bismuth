// Comet solver. Full equation D x = b, 16 lanes, native layout [site][24][16] per parity.
// Reliable updates use the full equation: x_o = A_oo^-1 (b_o - D_oe x_e), r_e = b_e - A_ee x_e - D_eo x_o.
// Then r_e is the whole residual up to the rounding of the odd rows, which the final check measures
// separately.
struct Tables2 {
    float4 *L = nullptr, *C = nullptr;
    int4 *N = nullptr;
    uint2 *B = nullptr; // packed correction RHS
    double *wide = nullptr;
    float *Bs = nullptr;
    double *parts = nullptr, *host = nullptr;
    int chunks = 0;
};
struct Full2 { // the FP64 side of a context, passable to kernels
    int half_vol;
    const double *wide;
    const Clover64 *d_cl64, *d_cl64_inv;
    const Clover32 *d_cl_inv;
    const uint8_t *d_twrap;
};
static Tables2 tab; // one context per process, as in the race drivers

// Partial norms per block of 8 sites: deterministic sums, no contended atomics.
__device__ __forceinline__ void block_sum(double v, int r, double *parts) {
    __shared__ double sh[128];
    sh[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 16) {
#pragma unroll
        for (int k = 1; k < 8; ++k)
            v += sh[16 * k + r];
        parts[16 * blockIdx.x + r] = v;
    }
}
__global__ void fold_parts(int rows, const double *parts, double *out) {
    double v = 0;
    int r = threadIdx.x % 16, j = blockIdx.x * 8 + threadIdx.x / 16;
    for (int i = j; i < rows; i += gridDim.x * 8)
        v += parts[16 * i + r];
    block_sum(v, r, out);
}
__device__ __forceinline__ void gather64(const double *p, int s, int r, double x[24]) {
#pragma unroll
    for (int k = 0; k < 24; ++k)
        x[k] = __ldg(p + (size_t(s) * 24 + k) * 16 + r);
}
template <typename T, typename Cl>
__device__ __forceinline__ void clover_fma(const Cl *cl, const T x[24], T y[24]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const T *v = x + 12 * h;
        T u[30];
#pragma unroll
        for (int i = 0; i < 15; ++i) {
            u[2 * i] = __ldg(&cl->u[h][i][0]);
            u[2 * i + 1] = __ldg(&cl->u[h][i][1]);
        }
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            T d = __ldg(&cl->d[h][r]), re = d * v[2 * r], im = d * v[2 * r + 1];
#pragma unroll
            for (int k = 0; k < 6; ++k)
                if (k != r) {
                    int lo = k < r ? k : r, hi = k < r ? r : k, i = lo * 5 - lo * (lo - 1) / 2 + hi - lo - 1;
                    T mr = u[2 * i], mi = k < r ? -u[2 * i + 1] : u[2 * i + 1];
                    re = fma(-mi, v[2 * k + 1], fma(mr, v[2 * k], re));
                    im = fma(mi, v[2 * k], fma(mr, v[2 * k + 1], im));
                }
            y[12 * h + 2 * r] = re;
            y[12 * h + 2 * r + 1] = im;
        }
    }
}
// Third row of a stored two-row link: conj(a x b).
__device__ __forceinline__ void link64(const double *p, double a[18]) {
#pragma unroll
    for (int i = 0; i < 12; ++i)
        a[i] = __ldg(p + i);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double *x = a, *y = a + 6;
        a[12 + 2 * i] = fma(x[2 * k + 1], y[2 * j + 1],
                            fma(-x[2 * k], y[2 * j], fma(-x[2 * j + 1], y[2 * k + 1], x[2 * j] * y[2 * k])));
        a[13 + 2 * i] =
            fma(x[2 * k + 1], y[2 * j],
                fma(x[2 * k], y[2 * j + 1], fma(-x[2 * j + 1], y[2 * k], -x[2 * j] * y[2 * k + 1])));
    }
}
// acc += c * (projected hop), c carries -1/2 and the boundary sign.
// The third row is invariant over all sites' visits, spin lanes and corrections.
__global__ void expand_links(int count, const double *src, double *dst) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) {
        double u[18];
        link64(src + i * 12, u);
        for (int k = 0; k < 18; k++)
            dst[18 * i + k] = u[k];
    }
}
template <int mu, bool back>
__device__ __forceinline__ void leg64(const double u[18], const double s[24], double c, double acc[24]) {
    constexpr int Q0[4] = {2, 3, 3, 2}, Q1[4] = {3, 2, 2, 3};
    constexpr int PM[4][2][2] = {{{0, 0}, {1, 1}}, {{2, 2}, {3, 3}}, {{0, 1}, {1, 0}}, {{2, 3}, {3, 2}}};
    constexpr int RM[4][2][2] = {{{0, 0}, {1, 1}}, {{3, 3}, {2, 2}}, {{0, 1}, {1, 0}}, {{3, 2}, {2, 3}}};
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        const int q = hs ? Q1[mu] : Q0[mu], pm = PM[mu][back][hs], rm = RM[mu][back][hs];
        double h[6];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            double ar = s[(hs * 3 + k) * 2], ai = s[(hs * 3 + k) * 2 + 1], br = s[(q * 3 + k) * 2],
                   bi = s[(q * 3 + k) * 2 + 1];
            h[2 * k] = pm == 0 ? ar + br : pm == 1 ? ar - br : pm == 2 ? ar - bi : ar + bi;
            h[2 * k + 1] = pm == 0 ? ai + bi : pm == 1 ? ai - bi : pm == 2 ? ai + br : ai - br;
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            double re = 0, im = 0;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                double wr = back ? u[6 * k + 2 * i] : u[6 * i + 2 * k],
                       wi = back ? -u[6 * k + 2 * i + 1] : u[6 * i + 2 * k + 1];
                re = k ? fma(wr, h[2 * k], re) : wr * h[0];
                im = k ? fma(wr, h[2 * k + 1], im) : wr * h[1];
                re = fma(-wi, h[2 * k + 1], re);
                im = fma(wi, h[2 * k], im);
            }
            int p = (hs * 3 + i) * 2, l = (q * 3 + i) * 2;
            acc[p] = fma(c, re, acc[p]);
            acc[p + 1] = fma(c, im, acc[p + 1]);
            if (rm == 0) {
                acc[l] = fma(c, re, acc[l]);
                acc[l + 1] = fma(c, im, acc[l + 1]);
            } else if (rm == 1) {
                acc[l] = fma(-c, re, acc[l]);
                acc[l + 1] = fma(-c, im, acc[l + 1]);
            } else if (rm == 2) {
                acc[l] = fma(-c, im, acc[l]);
                acc[l + 1] = fma(c, re, acc[l + 1]);
            } else {
                acc[l] = fma(c, im, acc[l]);
                acc[l + 1] = fma(-c, re, acc[l + 1]);
            }
        }
    }
}
template <int d>
__device__ __forceinline__ void legs64(const Full2 &g, int par, int s, const int n[8], uint8_t w, int r,
                                       const double *x, double acc[24]) {
    if constexpr (d < 8) {
        constexpr int mu = d / 2;
        constexpr bool back = d & 1;
        double c = (w & 4) || (mu == 0 && (w & (back ? 16 : 8))) ? 0.
                   : mu == 0 && (w & (back ? 2 : 1))             ? .5
                                                                 : -.5;
        size_t id = back ? size_t(1 - par) * g.half_vol + n[d] : size_t(par) * g.half_vol + s;
        double u[18], v[24];
#pragma unroll
        for (int k = 0; k < 18; k++)
            u[k] = __ldg(g.wide + (id * 4 + mu) * 18 + k);
        gather64(x, n[d], r, v);
        leg64<mu, back>(u, v, c, acc);
        legs64<d + 1>(g, par, s, n, w, r, x, acc);
    }
}
enum { ODD_X, EVEN_R0, EVEN_R, ODD_R };
// ODD_X:   y = x_o = f - A_oo^-1 D_oe x            (f = A_oo^-1 b_o)
// EVEN_R0: r = f - D_eo x                          (f = b_e, x_e = 0)
// EVEN_R:  r = f - A_ee e - D_eo x                 (f = b_e, e = x_e)
// ODD_R:   r = f - A_oo e - D_oe x                 (f = b_o, e = x_o), norm only
template <int mode>
__global__ void full2(Full2 g, const int4 *__restrict__ nb, const double *__restrict__ x,
                      const double *__restrict__ f, const double *__restrict__ e, double *__restrict__ y,
                      uint2 *__restrict__ B, float *__restrict__ Bs, double *parts, float *raw = nullptr,
                      const double *bo = nullptr, const unsigned long long *support = nullptr, int slice = 0,
                      int nt = 0) {
    constexpr int par = mode == ODD_X || mode == ODD_R;
    int tid = blockIdx.x * blockDim.x + threadIdx.x, q = tid / 16, r = tid % 16;
    double norm = 0;
    if (q < g.half_vol) {
        int4 n0 = __ldg(nb + 3 * q), n1 = __ldg(nb + 3 * q + 1);
        int s = __ldg(reinterpret_cast<const int *>(nb + 3 * q + 2));
        const int n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        size_t id = size_t(par) * g.half_vol + s;
        double acc[24] = {}, v[24];
        bool inside = true;
        if constexpr (mode == EVEN_R0) {
            if (nt <= 64) {
                int t = s / slice;
                auto m = *support;
                inside =
                    (m >> t & 1) || (m >> (t ? t - 1 : nt - 1) & 1) || (m >> (t + 1 == nt ? 0 : t + 1) & 1);
            }
        }
        if (inside)
            legs64<0>(g, par, s, n, __ldg(g.d_twrap + id), r, x, acc);
        if constexpr (mode == ODD_X) {
            double z[24];
            clover_fma(g.d_cl64_inv + id, acc, z);
            gather64(f, s, r, v);
#pragma unroll
            for (int k = 0; k < 24; k++) {
                v[k] -= z[k];
                y[(size_t(s) * 24 + k) * 16 + r] = v[k];
            }
            clover_fma(g.d_cl64 + id, v, z);
            gather64(bo, s, r, v);
#pragma unroll
            for (int k = 0; k < 24; k++) {
                double d = (v[k] - acc[k]) - z[k];
                norm += d * d;
            }
        } else {
            gather64(f, s, r, v);
#pragma unroll
            for (int k = 0; k < 24; ++k)
                v[k] -= acc[k];
            if constexpr (mode != EVEN_R0) {
                double u[24], z[24];
                gather64(e, s, r, u);
                clover_fma(g.d_cl64 + id, u, z);
#pragma unroll
                for (int k = 0; k < 24; ++k)
                    v[k] -= z[k];
            }
#pragma unroll
            for (int k = 0; k < 24; ++k)
                norm += v[k] * v[k];
            if constexpr (mode != ODD_R) {
                float a[24], z[24];
#pragma unroll
                for (int k = 0; k < 24; ++k) {
                    a[k] = (float)v[k];
                    if (raw)
                        raw[(s * 24 + k) * 16 + r] = a[k];
                }
                clover_fma(g.d_cl_inv + id, a, z);
                store2(z, top(z), 1.f, B + 48 * s + r, Bs + 16 * s + r);
            }
        }
    }
    block_sum(norm, r, parts);
}
// f = A_oo^-1 b_o and |b_e|^2 + |b_o|^2 per lane.
__global__ void start2(Full2 g, const double *__restrict__ be, const double *__restrict__ bo,
                       double *__restrict__ f, double *parts, unsigned long long *support, int slice) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, s = tid / 16, r = tid % 16;
    double norm = 0;
    if (s < g.half_vol) {
        double a[24], b[24], z[24];
        gather64(be, s, r, a);
        gather64(bo, s, r, b);
        clover_fma(g.d_cl64_inv + g.half_vol + s, b, z);
#pragma unroll
        for (int k = 0; k < 24; ++k) {
            norm += a[k] * a[k] + b[k] * b[k];
            f[(size_t(s) * 24 + k) * 16 + r] = z[k];
        }
    }
    if (norm != 0 && s / slice < 64)
        atomicOr(support, 1ull << (s / slice));
    block_sum(norm, r, parts);
}
// FP32 Schur defect recurrence. delta and tmp live in odd-solution storage
// only while it is invalid. The next true refresh reconstructs it from scratch.
__global__ void advance(int h, const Clover32 *__restrict__ cl, const Clover32 *__restrict__ inv,
                        const float *__restrict__ links, const int *__restrict__ fwd,
                        const int *__restrict__ bwd, const uint8_t *__restrict__ wraps,
                        const float *__restrict__ tmp, const float *__restrict__ delta,
                        float *__restrict__ raw, uint2 *__restrict__ b, float *__restrict__ bs,
                        double *parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, s = i / 16, r = i % 16;
    float n = 0;
    if (s < h) {
        uint8_t w = wraps[s];
        float a[24] = {}, u[18], v[24], z[24];
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int mu = d / 2;
            bool back = d & 1;
            int k = (back ? bwd : fwd)[4 * s + mu];
            float c = (w & 4) || (mu == 0 && (w & (back ? 16 : 8))) ? 0.f
                      : mu == 0 && (w & (back ? 2 : 1))             ? .5f
                                                                    : -.5f;
            unpack12_t(links + 12 * (4 * (back ? h + k : s) + mu), back, c, u);
#pragma unroll
            for (int j = 0; j < 24; j++)
                v[j] = tmp[(24 * k + j) * 16 + r];
            apply_hop_reg(v, a, u, mu, back);
        }
#pragma unroll
        for (int k = 0; k < 24; k++)
            v[k] = delta[(s * 24 + k) * 16 + r];
        clover_fma(cl + s, v, z);
#pragma unroll
        for (int k = 0; k < 24; k++) {
            int j = (s * 24 + k) * 16 + r;
            a[k] = raw[j] - (z[k] - a[k]);
            raw[j] = a[k];
            n = fmaf(a[k], a[k], n);
        }
        clover_fma(inv + s, a, z);
        store2(z, top(z), 1.f, b + 48 * s + r, bs + i);
    }
    block_sum(n, r, parts);
}
static void tables2_free() {
    for (void *p : {(void *)tab.wide, (void *)tab.L, (void *)tab.C, (void *)tab.N, (void *)tab.B,
                    (void *)tab.Bs, (void *)tab.parts})
        cudaFree(p);
    if (tab.host)
        cudaFreeHost(tab.host);
    tab = Tables2{};
}
static void tables2_build(DiracGpuCtx *g, int chunks) {
    tables2_free();
    size_t h = g->half_vol, v = 2 * h;
    gpu_ok(cudaMalloc(&tab.L, v * 18 * 16));
    gpu_ok(cudaMalloc(&tab.C, v * 9 * 16));
    gpu_ok(cudaMalloc(&tab.N, v * 3 * 16));
    gpu_ok(cudaMalloc(&tab.wide, v * 4 * 18 * sizeof(double)));
    expand_links<<<(v * 4 + 127) / 128, 128, 0, g->stream>>>(v * 4, g->d_links12_64, tab.wide);
    gpu_ok(cudaMalloc(&tab.B, h * 48 * 8));
    gpu_ok(cudaMalloc(&tab.Bs, h * 16 * 4));
    gpu_ok(cudaMalloc(&tab.parts, ((h + 7) / 8 + 64) * 16 * 8));
    gpu_ok(cudaMallocHost(&tab.host, 64 * 16 * 8));
    tab.chunks = chunks;
    int *order;
    gpu_ok(cudaMalloc(&order, v * sizeof(int)));
    auto cpu = static_cast<int *>(malloc(v * sizeof(int)));
    size_t q[2] = {0, h};
    // Processing order: blocks of z outermost, then the storage order inside a block.
    // Blocks need not divide the lattice evenly.
    for (int k = 0; k < chunks; ++k)
        for (int t = 0; t < g->lt; ++t)
            for (int z = k * g->lz / chunks; z < (k + 1) * g->lz / chunks; ++z)
                for (int y = 0; y < g->ly; ++y)
                    for (int x = 0; x < g->lx; ++x)
                        cpu[q[(t + x + y + z) & 1]++] = (((t * g->lz + z) * g->ly + y) * g->lx + x) >> 1;
    gpu_ok(cudaMemcpy(order, cpu, v * sizeof(int), cudaMemcpyHostToDevice));
    tables2<<<(v + 255) / 256, 256, 0, g->stream>>>(h, order, g->d_links12_h, g->d_cl_inv, g->d_fwd, g->d_bwd,
                                                    g->d_twrap, tab.L, tab.C, tab.N);
    gpu_ok(cudaGetLastError());
    gpu_ok(cudaStreamSynchronize(g->stream));
    cudaFree(order);
    free(cpu);
}
// Unscored breakdown (-DDUET_PROFILE): synchronises after each group, so totals are a little above the scored
// path.
enum { P_START, P_HOP, P_LAST, P_DEFECT, P_FINAL, P_COUNT };
struct Lap {
    cudaStream_t st;
    double sum[P_COUNT] = {};
    std::chrono::steady_clock::time_point t;
    void at(int group) {
#ifdef DUET_PROFILE
        gpu_ok(cudaStreamSynchronize(st));
        auto now = std::chrono::steady_clock::now();
        if (group >= 0)
            sum[group] += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
#endif
    }
};
struct Policy2 {
    double a;
    int cap;
    double rate, margin;
};
// 0 solved, 1 not converged, -3 unsuitable input; no fallback
static int solve2(DiracGpuCtx *g, Policy2 p, double tol, int limit, double *worst, int *mv, int *cycles,
                  double *inner) {
    int h = g->half_vol, grid = int((size_t(h) * 16 + 127) / 128);
    auto st = g->stream;
    Full2 G{h, tab.wide, g->d_cl64, g->d_cl64_inv, g->d_cl_inv, g->d_twrap};
    Hop2 even{tab.L, tab.C, tab.N}, odd{tab.L + 18 * size_t(h), tab.C + 9 * size_t(h), tab.N + 3 * size_t(h)};
    auto S = reinterpret_cast<uint2 *>(g->ws_hx), T = reinterpret_cast<uint2 *>(g->ws_ht);
    float *Ss = g->ws_sx, *Ts = g->ws_st;
    double *f = g->ws_bt64, *xe = g->ws_xe64, *xo = g->ws_xo64, bn[16], rn[16];
    auto total = [&](double out[16]) {
        fold_parts<<<8, 128, 0, st>>>(grid, tab.parts, tab.parts + size_t(grid) * 16);
        gpu_ok(cudaGetLastError());
        gpu_ok(
            cudaMemcpyAsync(tab.host, tab.parts + size_t(grid) * 16, 8 * 16 * 8, cudaMemcpyDeviceToHost, st));
        gpu_ok(cudaStreamSynchronize(st));
        for (int r = 0; r < 16; ++r) {
            out[r] = 0;
            for (int i = 0; i < 8; ++i)
                out[r] += tab.host[16 * i + r];
        }
    };
    auto t0 = std::chrono::steady_clock::now();
    const double stop = .9 * tol;
    Lap lap{st};
    lap.at(-1);
    *mv = *cycles = 0;
    auto support = reinterpret_cast<unsigned long long *>(g->ws_n2);
    gpu_ok(cudaMemsetAsync(support, 0, 8, st));
    start2<<<grid, 128, 0, st>>>(G, g->ws_be64, g->ws_bo64, f, tab.parts, support, h / g->lt);
    unsigned long long origin = 0;
    gpu_ok(cudaMemcpyAsync(&origin, support, 8, cudaMemcpyDeviceToHost, st));
    total(bn);
    for (double v : bn)
        if (!(v > 1e-200 && v < 1e200))
            return -3;
    size_t nf = size_t(h) * 384;
    float *raw = g->ws_pool, *delta = reinterpret_cast<float *>(xo), *tmp = delta + nf;
    full2<EVEN_R0><<<grid, 128, 0, st>>>(G, tab.N, f, g->ws_be64, nullptr, nullptr, tab.B, tab.Bs, tab.parts,
                                         raw, nullptr, support, h / g->lt, g->lt);
    total(rn);
    lap.at(P_START);
    // D_oe and D_eo each enlarge the temporal support by at most one.
    // T and S must be zero in the halo before the frontier first reaches it.
    auto grow = [&](unsigned long long m) {
        if (g->lt > 64 || m == ~0ull)
            return ~0ull;
        const auto all = ~0ull >> (64 - g->lt);
        m |= ((m << 1) | (m >> 1) | (m >> (g->lt - 1)) | (m << (g->lt - 1))) & all;
        return m == all ? ~0ull : m;
    };
    auto live = grow(origin);
    if (live != ~0ull) {
        gpu_ok(cudaMemsetAsync(T, 128, nf, st));
        gpu_ok(cudaMemsetAsync(Ts, 0, h * 64, st));
    }
    // Carry only the local correction defect in FP32. An approximate norm
    // can schedule another correction but never terminates the solve.
    bool cheap = false;
    double anchor = INFINITY;
    double last = INFINITY, ro[16]{};
    for (;;) {
        double rel = 0;
        for (int r = 0; r < 16; ++r) {
            double v = sqrt(rn[r] / bn[r]);
            if (!std::isfinite(v))
                return -3;
            rel = fmax(rel, v);
        }
        ++*cycles;
        if (*cycles > 1 && rel <= stop && !cheap)
            break;
        if (rel >= last || *cycles > 20)
            return 1; // a short last correction may gain little; no gain at all is a stall
        last = rel;
        double debt = rel > stop ? log(rel / stop) : 0;
        int pairs = std::max(1, std::min(p.cap, int(ceil(debt / p.rate + p.margin)))), hops = 2 * pairs - 1;

#ifdef DUET_PILOT
        fprintf(stderr, "COMET cycle=%d worst=%.6g a=%.4g pairs=%d\n", *cycles, rel, p.a, pairs);
#endif
        // Refresh after significant cancellation, or on a predicted final group.
        // Both constants are heuristics for normalized distillation inputs.
        if (!cheap)
            anchor = rel;
        cheap = (rel > anchor * 0.0007 || anchor < 2e-5) && pairs == p.cap && debt > p.rate * (p.cap + .1);
        if (*mv + hops + int(cheap) > limit)
            return 1;
        float a = float(p.a);
        // S = b, then pairs-1 times S = b + K(aKS + (1-a)S), then x += (1 + aK)S.
        gpu_ok(cudaMemcpyAsync(S, tab.B, size_t(h) * 384, cudaMemcpyDeviceToDevice, st));
        gpu_ok(cudaMemcpyAsync(Ss, tab.Bs, size_t(h) * 64, cudaMemcpyDeviceToDevice, st));
        for (int i = 0; i < hops - 1; ++i) {
            live = grow(live);
            hop2<PLAIN><<<grid, 128, 0, st>>>(h, odd, S, Ss, T, Ts, nullptr, nullptr, a, live, h / g->lt);
            live = grow(live);
            if (i & 1)
                hop2<PLUS><<<grid, 128, 0, st>>>(h, even, T, Ts, S, Ss, tab.B, tab.Bs, a, live, h / g->lt);
            else
                hop2<MIX><<<grid, 128, 0, st>>>(h, even, T, Ts, S, Ss, nullptr, nullptr, a, live, h / g->lt);
        }
        live = ~0ull;
        lap.at(P_HOP);
        hop2<PLAIN><<<grid, 128, 0, st>>>(h, odd, S, Ss, T, Ts, nullptr, nullptr, a);

        if (*cycles == 1)
            last2<true><<<grid, 128, 0, st>>>(h, even, T, Ts, S, Ss, xe, a, cheap ? delta : nullptr);
        else
            last2<false><<<grid, 128, 0, st>>>(h, even, T, Ts, S, Ss, xe, a, cheap ? delta : nullptr);
        *mv += hops + int(cheap);
        lap.at(P_LAST);
        if (cheap) {
            hop_fused_mrhs_k<float, Clover32, 16><<<grid, 128, 0, st>>>(
                h, 1, 0, g->d_links12, g->d_cl_inv, g->d_fwd, g->d_bwd, g->d_twrap, delta, nullptr, tmp, 16);
            advance<<<grid, 128, 0, st>>>(h, g->d_cl, g->d_cl_inv, g->d_links12, g->d_fwd, g->d_bwd,
                                          g->d_twrap, tmp, delta, raw, tab.B, tab.Bs, tab.parts);
        } else {
            full2<ODD_X><<<grid, 128, 0, st>>>(G, tab.N + 3 * size_t(h), xe, f, nullptr, xo, nullptr, nullptr,
                                               tab.parts, nullptr, g->ws_bo64);
            total(ro);
            full2<EVEN_R>
                <<<grid, 128, 0, st>>>(G, tab.N, xo, g->ws_be64, xe, nullptr, tab.B, tab.Bs, tab.parts, raw);
        }
        total(rn);
        lap.at(P_DEFECT);
    }
    lap.at(P_FINAL);
    *worst = 0;
    for (int r = 0; r < 16; ++r)
        *worst = worst_of(*worst, sqrt((rn[r] + ro[r]) / bn[r]));
    *inner = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#ifdef DUET_PROFILE
    printf("PROFILE_COMET "
           "{\"start\":%.4f,\"hops\":%.4f,\"last\":%.4f,\"defect\":%.4f,\"final\":%.4f,\"mv\":%d,\"cycles\":%"
           "d}\n",
           lap.sum[0], lap.sum[1], lap.sum[2], lap.sum[3], lap.sum[4], *mv, *cycles - 1);
#endif
    return *worst <= tol ? 0 : 1;
}
