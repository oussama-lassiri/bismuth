// D21a: on-GPU two-grid MG setup (included at the end of dirac_gpu.cu). bdims[mu] = 4 if dims[mu] % 4 == 0 && dims[mu] >= 8, else 2; n_vec = 8 chiral-split test
// vectors -> nc = 16 coarse DOFs per block (DOF k < 8: sp 0,1 of vector k; DOF 8+k: sp 2,3). FP16 P with FP32 scales; FP32 D_c = P^H D P built from that stored P.
#include <vector>
struct DiracMgCtx {
    DiracGpuCtx *g; int bdims[4], cdims[4], cvol, bvol, n_vec, nc;
    int *d_blk_sites, *d_blk_of_id, *d_loc_of_id, *d_cfwd, *d_cbwd; // [cvol*bvol] fine id of (c, loc); [vol] c of id; [vol] loc of id; [cvol*4] coarse nbrs
    __half *d_p_h; float *d_p_sc, *d_dc; // p_h [cvol][k 0..8][loc][24] (q = (sp*3 + c)*2 + ri), P_dof = p_h * p_sc[c*16 + dof]; dc [cvol][dir: 0 diag, 1+mu fwd, 5+mu bwd hops][col 16][row 16][re, im]
};
__global__ void mg_init_tv_k(int half_vol, int R, uint64_t seed, double *__restrict__ be64, double *__restrict__ bo64) { // splitmix64 -> uniform [-1, 1), [s][24][R] both parities
    size_t n = (size_t)half_vol * 24 * R, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; uint64_t z = seed + (i + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31;
    if (i < 2 * n) (i < n ? be64 : bo64)[i % n] = (double)(z >> 11) * 2.220446049250313e-16 - 1.0; }
// Butterfly over the warp's lanes (blockDim = bvol, a power of 2): every lane ends with the same sum (or max of .x).
__device__ __forceinline__ float2 mg_wred(float2 v, bool mx) { unsigned m = blockDim.x >= 32 ? 0xffffffffu : (1u << blockDim.x) - 1u;
    for (int o = min(16, (int)blockDim.x >> 1); o > 0; o >>= 1) { float a = __shfl_xor_sync(m, v.x, o); v.x = mx ? fmaxf(v.x, a) : v.x + a; v.y += __shfl_xor_sync(m, v.y, o); } return v; }
__device__ __forceinline__ float2 mg_bred(float2 v, float2 *sh, bool mx) { // block-wide, warps combined in fixed order (deterministic)
    v = mg_wred(v, mx); __syncthreads(); if (!(threadIdx.x & 31)) sh[threadIdx.x >> 5] = v; __syncthreads();
    v = sh[0]; for (int w = 1; w < (int)((blockDim.x + 31) >> 5); ++w) { v.x = mx ? fmaxf(v.x, sh[w].x) : v.x + sh[w].x; v.y += sh[w].y; } return v; }
// One CUDA block per coarse block c, thread = loc. Per chirality: MGS2 over the 8 test vectors restricted to the block, then FP16 store.
__global__ void __launch_bounds__(256) mg_orthonorm_p_k(int cvol, int bvol, int half_vol, const int *__restrict__ blk_sites, const double *__restrict__ xe64,
                                                        const double *__restrict__ xo64, __half *__restrict__ p_h, float *__restrict__ p_sc) {
    __shared__ float2 sh[8]; int c = blockIdx.x, l = threadIdx.x, id = __ldg(blk_sites + (size_t)c * bvol + l);
    const double *x = (id < half_vol ? xe64 : xo64) + (size_t)(id % half_vol) * 24 * 8; // [s][24][R = 8]: vector k, entry q at x[q*8 + k]
    for (int ch = 0; ch < 2; ++ch) { float v[8][12];
        _Pragma("unroll") for (int k = 0; k < 8; ++k) {
            _Pragma("unroll") for (int i = 0; i < 12; ++i) v[k][i] = (float)__ldg(x + (ch * 12 + i) * 8 + k);
            _Pragma("unroll") for (int j = 0; j < 2 * k; ++j) { float2 d = make_float2(0.f, 0.f); // two passes: v_k -= <v_j, v_k> v_j for j < k
                _Pragma("unroll") for (int i = 0; i < 12; i += 2) { d.x += v[j % k][i] * v[k][i] + v[j % k][i + 1] * v[k][i + 1]; d.y += v[j % k][i] * v[k][i + 1] - v[j % k][i + 1] * v[k][i]; }
                d = mg_bred(d, sh, false); _Pragma("unroll") for (int i = 0; i < 12; i += 2) { float a = v[k][i] - (d.x * v[j % k][i] - d.y * v[j % k][i + 1]); v[k][i + 1] -= d.x * v[j % k][i + 1] + d.y * v[j % k][i]; v[k][i] = a; }
            }
            float2 n = make_float2(0.f, 0.f), m = n; _Pragma("unroll") for (int i = 0; i < 12; ++i) n.x += v[k][i] * v[k][i];
            float inv = rsqrtf(mg_bred(n, sh, false).x); _Pragma("unroll") for (int i = 0; i < 12; ++i) { v[k][i] *= inv; m.x = fmaxf(m.x, fabsf(v[k][i])); }
            float sc = mg_bred(m, sh, true).x / 32768.f; sc = sc > 0.f ? sc : 1.f; n.x = 0.f; __half *ph = p_h + (((size_t)c * 8 + k) * bvol + l) * 24 + ch * 12; // max |entry| -> 32768: no FP16 underflow
            _Pragma("unroll") for (int i = 0; i < 12; ++i) { __half h = __float2half_rn(v[k][i] / sc); ph[i] = h; float q = __half2float(h) * sc; n.x += q * q; }
            n = mg_bred(n, sh, false); if (l == 0) p_sc[c * 16 + ch * 8 + k] = sc * rsqrtf(n.x); // fold the stored FP16 vector's norm into its scale: diag(P^H P) = 1 to FP32
        } } }
// P column `col` of block cb at local site lb as a 24-float spinor (the other chirality is zero).
__device__ __forceinline__ void mg_ld_p(const __half *__restrict__ p_h, const float *__restrict__ p_sc, int bvol, int cb, int lb, int col, float s[24]) {
    const __half *p = p_h + (((size_t)cb * 8 + (col & 7)) * bvol + lb) * 24; float sc = __ldg(p_sc + cb * 16 + col);
    _Pragma("unroll") for (int i = 0; i < 24; ++i) s[i] = (i / 12 == (col >> 3)) ? __half2float(p[i]) * sc : 0.f; }
// part[row] (written by lane 0 of each warp) = warp sum of P_row(c, l)^H t over the row's chirality, for all 16 rows.
__device__ __forceinline__ void mg_proj(const __half *__restrict__ p_h, const float *__restrict__ p_sc, int bvol, int c, int l, const float t[24], float2 *part) {
    _Pragma("unroll 1") for (int k = 0; k < 8; ++k) { // runtime loop over k bounds register pressure (16 unrolled rows spill); rows k (sp 0,1) and 8+k (sp 2,3)
        _Pragma("unroll") for (int h = 0; h < 2; ++h) { const __half *p = p_h + (((size_t)c * 8 + k) * bvol + l) * 24 + h * 12; float sc = __ldg(p_sc + c * 16 + h * 8 + k); float2 d = make_float2(0.f, 0.f);
            _Pragma("unroll") for (int i = 0; i < 12; i += 2) { float pr = __half2float(p[i]), pi = __half2float(p[i + 1]), tr = t[h * 12 + i], ti = t[h * 12 + i + 1]; d.x += pr * tr + pi * ti; d.y += pr * ti - pi * tr; }
            d = mg_wred(make_float2(d.x * sc, d.y * sc), false); if (!(threadIdx.x & 31)) part[h * 8 + k] = d;
        } } }
// One CUDA block per coarse block c, thread = loc. For each column: A P_col and in-block hops -> dir 0, each out-of-block hop -> dir 1+mu / 5+mu.
__global__ void __launch_bounds__(256) mg_build_dc_k(int bvol, int half_vol, const int *__restrict__ blk_sites, const int *__restrict__ blk_of_id, const int *__restrict__ loc_of_id,
    const float *__restrict__ links12, const Clover32 *__restrict__ cl, const int *__restrict__ fwd, const int *__restrict__ bwd, const uint8_t *__restrict__ twrap,
    const __half *__restrict__ p_h, const float *__restrict__ p_sc, float *__restrict__ dc) {
    __shared__ float2 part[8][9][16]; // [warp][dir][row]
    int c = blockIdx.x, l = threadIdx.x, nw = (bvol + 31) >> 5, id = __ldg(blk_sites + (size_t)c * bvol + l), opp = (1 - id / half_vol) * half_vol; uint8_t wrap = __ldg(twrap + id);
    for (int col = 0; col < 16; ++col) { float src[24], in[24], t[24], u[18];
        mg_ld_p(p_h, p_sc, bvol, c, l, col, src); apply_clover_reg(cl + id, src, in);
        _Pragma("unroll") for (int mu = 0; mu < 4; ++mu) _Pragma("unroll") for (int b = 0; b < 2; ++b) { // b = 0: forward hop (link at id), 1: backward (daggered link at nb); signs as hop_fused_mrhs_k
            int nb = opp + __ldg((b ? bwd : fwd) + id * 4 + mu), cn = __ldg(blk_of_id + nb);
            unpack12_t(links12 + ((size_t)(b ? nb : id) * 4 + mu) * 12, b == 1, (mu == 0 && (wrap & (1 << b))) ? 0.5f : -0.5f, u);
            mg_ld_p(p_h, p_sc, bvol, cn, __ldg(loc_of_id + nb), col, src); _Pragma("unroll") for (int k = 0; k < 24; ++k) t[k] = 0.f;
            apply_hop_reg(src, t, u, mu, b == 1);
            _Pragma("unroll") for (int k = 0; k < 24; ++k) { in[k] += (cn == c) ? t[k] : 0.f; t[k] = (cn == c) ? 0.f : t[k]; }
            mg_proj(p_h, p_sc, bvol, c, l, t, part[l >> 5][1 + mu + 4 * b]);
        }
        mg_proj(p_h, p_sc, bvol, c, l, in, part[l >> 5][0]); __syncthreads();
        for (int e = l; e < 144; e += bvol) { // e = dir*16 + row; warps summed in fixed order
            float2 a = part[0][e / 16][e % 16]; for (int w = 1; w < nw; ++w) { a.x += part[w][e / 16][e % 16].x; a.y += part[w][e / 16][e % 16].y; }
            float *o = dc + ((((size_t)c * 9 + e / 16) * 16 + col) * 16 + e % 16) * 2; o[0] = a.x; o[1] = a.y; }
        __syncthreads(); } }
extern "C" {
void dirac_gpu_mg_destroy(DiracMgCtx *mg) {
    if (mg) { cudaFree(mg->d_blk_sites); cudaFree(mg->d_blk_of_id); cudaFree(mg->d_loc_of_id); cudaFree(mg->d_cfwd); cudaFree(mg->d_cbwd); cudaFree(mg->d_p_h); cudaFree(mg->d_p_sc); cudaFree(mg->d_dc); delete mg; } }
// 8 random RHS -> full solve (scaled-FP16 mode 4, tol 1e-3, <= setup_iters) -> per-block chiral MGS2 -> D_c. nullptr on bad args, CUDA error or NaN.
DiracMgCtx* dirac_gpu_mg_setup(DiracGpuCtx *ctx, int setup_iters, uint64_t seed, double *out_setup_ms) {
    if (!ctx || setup_iters < 1) return nullptr; std::lock_guard<std::mutex> lk(ctx->mtx); auto t0 = std::chrono::steady_clock::now();
    DiracMgCtx *mg = new DiracMgCtx{}; mg->g = ctx; mg->n_vec = 8; mg->nc = 16; mg->bvol = mg->cvol = 1;
    int d[4] = {ctx->lt, ctx->lx, ctx->ly, ctx->lz}, *bd = mg->bdims, *cd = mg->cdims, hv = ctx->half_vol, cnt[2] = {0, 0}, rk = 0;
    for (int mu = 0; mu < 4; ++mu) { bd[mu] = (d[mu] % 4 == 0 && d[mu] >= 8) ? 4 : 2; cd[mu] = d[mu] / bd[mu]; mg->bvol *= bd[mu]; mg->cvol *= cd[mu]; }
    int cs[4] = {cd[1] * cd[2] * cd[3], cd[2] * cd[3], cd[3], 1}, cv = mg->cvol, bv = mg->bvol;
    std::vector<int> bs((size_t)cv * bv), bo(ctx->vol), lo(ctx->vol), cf(cv * 4), cb(cv * 4), fill(cv, 0);
    for (int t = 0; t < d[0]; ++t) for (int z = 0; z < d[3]; ++z) for (int y = 0; y < d[2]; ++y) for (int x = 0; x < d[1]; ++x) { // Lattice::new order, x innermost
        int p = (t + x + y + z) & 1, id = p * hv + cnt[p]++, c = t / bd[0] * cs[0] + x / bd[1] * cs[1] + y / bd[2] * cs[2] + z / bd[3];
        bo[id] = c; lo[id] = fill[c]; bs[(size_t)c * bv + fill[c]++] = id; }
    for (int c = 0; c < cv; ++c) for (int mu = 0; mu < 4; ++mu) { int x = (c / cs[mu]) % cd[mu];
        cf[c * 4 + mu] = c + ((x + 1) % cd[mu] - x) * cs[mu]; cb[c * 4 + mu] = c + ((x + cd[mu] - 1) % cd[mu] - x) * cs[mu]; }
    size_t np = (size_t)cv * 8 * bv * 24, ndc = (size_t)cv * 9 * 512, nv = (size_t)hv * 24 * 8 * 2; cudaStream_t st = ctx->stream;
    bool ok = !cudaMalloc(&mg->d_blk_sites, bs.size() * 4) && !cudaMalloc(&mg->d_blk_of_id, bo.size() * 4) && !cudaMalloc(&mg->d_loc_of_id, lo.size() * 4)
        && !cudaMalloc(&mg->d_cfwd, cf.size() * 4) && !cudaMalloc(&mg->d_cbwd, cb.size() * 4) && !cudaMalloc(&mg->d_p_h, np * 2) && !cudaMalloc(&mg->d_p_sc, (size_t)cv * 64)
        && !cudaMalloc(&mg->d_dc, ndc * 4) && !cudaMemcpyAsync(mg->d_blk_sites, bs.data(), bs.size() * 4, cudaMemcpyHostToDevice, st)
        && !cudaMemcpyAsync(mg->d_blk_of_id, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice, st) && !cudaMemcpyAsync(mg->d_loc_of_id, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice, st)
        && !cudaMemcpyAsync(mg->d_cfwd, cf.data(), cf.size() * 4, cudaMemcpyHostToDevice, st) && !cudaMemcpyAsync(mg->d_cbwd, cb.data(), cb.size() * 4, cudaMemcpyHostToDevice, st)
        && !ensure_full_ws_locked(ctx, 8, true, false);
    if (ok) { // test vectors: x = D^{-1} b for 8 random b (both parities), left in ws_xe64 / ws_xo64 as [s][24][8]; rk 1 (budget hit) is still usable
        mg_init_tv_k<<<(unsigned)((nv + 255) / 256), 256, 0, st>>>(hv, 8, seed, ctx->ws_be64, ctx->ws_bo64);
        rk = solve_full_dev_locked(ctx, 8, 4, 1e-3, setup_iters, nullptr, nullptr, nullptr, nullptr); ok = rk == 0 || rk == 1; }
    if (ok) { mg_orthonorm_p_k<<<cv, bv, 0, st>>>(cv, bv, hv, mg->d_blk_sites, ctx->ws_xe64, ctx->ws_xo64, mg->d_p_h, mg->d_p_sc);
        mg_build_dc_k<<<cv, bv, 0, st>>>(bv, hv, mg->d_blk_sites, mg->d_blk_of_id, mg->d_loc_of_id, ctx->d_links12, ctx->d_cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, mg->d_p_h, mg->d_p_sc, mg->d_dc); ok = !cudaGetLastError(); }
    ok = (cudaStreamSynchronize(st) == cudaSuccess) && ok; if (out_setup_ms) *out_setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) { dirac_gpu_mg_destroy(mg); mg = nullptr; } return mg; }
// Max over blocks of ||X - G5 Y^H G5||_F / ||X||_F for (X, Y) = (D_c[c][0], same) and (D_c[c][1+mu], D_c[cfwd(c, mu)][5+mu]). NaN on CUDA error.
double dirac_gpu_mg_check_g5(DiracMgCtx *mg) {
    if (!mg) return NAN; std::vector<float> dc((size_t)mg->cvol * 9 * 512); std::vector<int> cf(mg->cvol * 4); double worst = 0.0;
    if (cudaMemcpy(dc.data(), mg->d_dc, dc.size() * 4, cudaMemcpyDeviceToHost) || cudaMemcpy(cf.data(), mg->d_cfwd, cf.size() * 4, cudaMemcpyDeviceToHost)) return NAN;
    for (int c = 0; c < mg->cvol; ++c) for (int dir = 0; dir < 5; ++dir) {
        const float *X = &dc[((size_t)c * 9 + dir) * 512], *Y = dir ? &dc[((size_t)cf[c * 4 + dir - 1] * 9 + 4 + dir) * 512] : X; double num = 0.0, den = 0.0;
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) { // X(i, j) vs s_i s_j conj(Y(j, i)), col-major (col*16 + row)*2
            double s = ((i < 8) == (j < 8)) ? 1.0 : -1.0, xr = X[(j * 16 + i) * 2], xi = X[(j * 16 + i) * 2 + 1], yr = s * Y[(i * 16 + j) * 2], yi = -s * Y[(i * 16 + j) * 2 + 1];
            num += (xr - yr) * (xr - yr) + (xi - yi) * (xi - yi); den += xr * xr + xi * xi; }
        worst = worst_of(worst, den > 0.0 ? sqrt(num / den) : (num > 0.0 ? INFINITY : 0.0)); }
    return worst; }
} // extern "C"
