// D21a: on-GPU two-grid MG setup (included at the end of dirac_gpu.cu). bdims[mu] = 4 if dims[mu] % 4 == 0 && dims[mu] >= 8, else 2; n_vec = 8 chiral-split test
// vectors -> nc = 16 coarse DOFs per block (DOF k < 8: sp 0,1 of vector k; DOF 8+k: sp 2,3). FP16 P with FP32 scales; FP32 D_c = P^H D P built from that stored P.
#include <vector>
struct DiracMgCtx {
    DiracGpuCtx *g; int bdims[4], cdims[4], cvol, bvol, n_vec, nc;
    int *d_blk_sites, *d_blk_of_id, *d_loc_of_id, *d_cfwd, *d_cbwd; // [cvol*bvol] fine id of (c, loc); [vol] c of id; [vol] loc of id; [cvol*4] coarse nbrs
    __half *d_p_h; float *d_p_sc, *d_dc; // p_h [cvol][k 0..8][loc][24] (q = (sp*3 + c)*2 + ri), P_dof = p_h * p_sc[c*16 + dof]; dc [cvol][dir: 0 diag, 1+mu fwd, 5+mu bwd hops][col 16][row 16][re, im]
    int c_cap_R; float *c_ws; // D21b coarse BiCGStab scratch: 8 vectors [cvol*16][re, im][c_cap_R], then 352 FP64 scalars (lazy, mg_ensure_cws)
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
// D21b V-cycle. Coarse vectors [cvol][16 rows][re, im][R]; fine even spinors [s][24][R]. R-coalesced restrict/prolong for 2^4 blocks (bvol=16: exactly 1 even site per pair (y, y+8)).
__global__ void __launch_bounds__(256) mg_restrict_e_k(int bvol, int half_vol, int R, const int *__restrict__ blk_sites, const __half *__restrict__ p_h, const float *__restrict__ p_sc,
                                                       const float *__restrict__ re_in, float *__restrict__ rc_out) {
    __shared__ float sh[8][4][32]; int c = blockIdx.x, r = threadIdx.x, y = threadIdx.y;
    int id0 = __ldg(blk_sites + (size_t)c * bvol + y), id1 = __ldg(blk_sites + (size_t)c * bvol + y + 8), l = id0 < half_vol ? y : y + 8, id = id0 < half_vol ? id0 : id1;
    float t[24]; _Pragma("unroll") for (int q = 0; q < 24; ++q) t[q] = r < R ? __ldg(re_in + ((size_t)id * 24 + q) * R + r) : 0.f;
    _Pragma("unroll 1") for (int k = 0; k < 8; ++k) {
        _Pragma("unroll") for (int ch = 0; ch < 2; ++ch) { const __half *p = p_h + (((size_t)c * 8 + k) * bvol + l) * 24 + ch * 12;
            float sc = __ldg(p_sc + c * 16 + ch * 8 + k), dr = 0.f, di = 0.f;
            _Pragma("unroll") for (int i = 0; i < 12; i += 2) { float pr = __half2float(p[i]), pi = __half2float(p[i + 1]); dr += pr * t[ch * 12 + i] + pi * t[ch * 12 + i + 1]; di += pr * t[ch * 12 + i + 1] - pi * t[ch * 12 + i]; }
            sh[y][ch * 2][r] = dr * sc; sh[y][ch * 2 + 1][r] = di * sc; }
        __syncthreads();
        if (y < 4 && r < R) { float a = 0.f; _Pragma("unroll") for (int w = 0; w < 8; ++w) a += sh[w][y][r];
            int ch = y >> 1, ri = y & 1; rc_out[((size_t)c * 32 + (ch * 8 + k) * 2 + ri) * R + r] = a; }
        __syncthreads(); } }
// ze_e = (P ec)_e: R-coalesced across threadIdx.x = r; p_h broadcast across warp.
__global__ void __launch_bounds__(256) mg_prolong_e_k(int bvol, int half_vol, int R, const int *__restrict__ blk_sites, const __half *__restrict__ p_h, const float *__restrict__ p_sc,
                                                      const float *__restrict__ ec_in, float *__restrict__ ze_out) {
    int c = blockIdx.x, r = threadIdx.x, y = threadIdx.y; if (r >= R) return;
    int id0 = __ldg(blk_sites + (size_t)c * bvol + y), id1 = __ldg(blk_sites + (size_t)c * bvol + y + 8), l = id0 < half_vol ? y : y + 8, id = id0 < half_vol ? id0 : id1;
    float o[24]; _Pragma("unroll") for (int q = 0; q < 24; ++q) o[q] = 0.f;
    _Pragma("unroll 1") for (int k = 0; k < 8; ++k) _Pragma("unroll") for (int ch = 0; ch < 2; ++ch) { const __half *p = p_h + (((size_t)c * 8 + k) * bvol + l) * 24 + ch * 12;
        const float *e = ec_in + ((size_t)c * 32 + (ch * 8 + k) * 2) * R + r; float sc = __ldg(p_sc + c * 16 + ch * 8 + k), er = __ldg(e) * sc, ei = __ldg(e + R) * sc;
        _Pragma("unroll") for (int i = 0; i < 12; i += 2) { float pr = __half2float(p[i]), pi = __half2float(p[i + 1]); o[ch * 12 + i] += pr * er - pi * ei; o[ch * 12 + i + 1] += pr * ei + pi * er; } }
    _Pragma("unroll") for (int q = 0; q < 24; ++q) ze_out[((size_t)id * 24 + q) * R + r] = o[q]; }
// y = D_c x (9-point). Block = coarse site c, thread = (row, rl), r = rl, rl + 16, ...; D_c (cvol * 18 KiB) stays L2-resident across launches.
__global__ void __launch_bounds__(256) mg_coarse_apply_k(int cvol, int R, const float *__restrict__ dc, const int *__restrict__ cfwd, const int *__restrict__ cbwd, const float *__restrict__ x, float *__restrict__ y) {
    int c = blockIdx.x, row = threadIdx.x >> 4, rl = threadIdx.x & 15;
    for (int r = rl; r < R; r += 16) { float ar = 0.f, ai = 0.f;
        for (int dir = 0; dir < 9; ++dir) { int nb = dir == 0 ? c : (dir <= 4 ? __ldg(cfwd + c * 4 + dir - 1) : __ldg(cbwd + c * 4 + dir - 5)); const float *d = dc + (((size_t)c * 9 + dir) * 16 * 16 + row) * 2, *xv = x + (size_t)nb * 32 * R + r;
            _Pragma("unroll") for (int col = 0; col < 16; ++col) { float dr = __ldg(d + col * 32), di = __ldg(d + col * 32 + 1), xr = __ldg(xv + col * 2 * R), xi = __ldg(xv + (col * 2 + 1) * R); ar += dr * xr - di * xi; ai += dr * xi + di * xr; } }
        y[((size_t)c * 32 + row * 2) * R + r] = ar; y[((size_t)c * 32 + row * 2 + 1) * R + r] = ai; } }
// out_dot[r] += sum conj(a) b, out_n2[r] += ||b||^2 over n_c16 complex rows ([n][re, im][R]). Block (32, 8): threadIdx.x = r; grid <= 128 keeps atomics few.
__global__ void __launch_bounds__(256) mg_c_dot_k(int n_c16, int R, const float *__restrict__ a, const float *__restrict__ b, double *__restrict__ out_dot, double *__restrict__ out_n2) {
    __shared__ double sh[3][8][32]; int r = threadIdx.x, y = threadIdx.y; float d[3] = {0.f, 0.f, 0.f}; double s[3];
    for (int i = blockIdx.x * 8 + y; r < R && i < n_c16; i += gridDim.x * 8) { size_t o = (size_t)i * 2 * R + r; float ar = a[o], ai = a[o + R], br = b[o], bi = b[o + R];
        d[0] += ar * br + ai * bi; d[1] += ar * bi - ai * br; d[2] += br * br + bi * bi; }
    for (int k = 0; k < 3; ++k) sh[k][y][r] = d[k]; __syncthreads(); if (y || r >= R) return;
    for (int k = 0; k < 3; ++k) { s[k] = 0.0; for (int w = 0; w < 8; ++w) s[k] += sh[k][w][r]; } // fixed order within the block
    if (out_dot) { atomicAdd(out_dot + 2 * r, s[0]); atomicAdd(out_dot + 2 * r + 1, s[1]); } if (out_n2) atomicAdd(out_n2 + r, s[2]); }
// BiCGStab updates on [n][re, im][R] (inactive r untouched). c1 = {rho[2R] at 0, <r0,v>[2R] at 64}, c2 = {<s,t>[2R] at 0, ||t||^2[R] at 64, rho_new[2R] at 128}.
// alpha = rho/<r0,v>, omega = conj(<s,t>)/||t||^2, beta = (rho_new/rho)(alpha/omega); a zero denominator gives 0.
// mode 0: out = a - alpha b | 1: out += alpha a + omega b, out2 = b - omega r0 | 2: out = a + beta (out - omega b) | 3: out = a - b | 4: out += a
__global__ void __launch_bounds__(256) mg_c_upd_k(int n_c16, int R, int mode, const float *__restrict__ r0, const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ out,
                                                  float *__restrict__ out2, const double *__restrict__ c1, const double *__restrict__ c2, const uint8_t *__restrict__ act) {
    __shared__ float2 cf[3][32]; auto dv = [](double ar, double ai, double br, double bi) { double q = br * br + bi * bi; return q > 0.0 ? make_double2((ar * br + ai * bi) / q, (ai * br - ar * bi) / q) : make_double2(0.0, 0.0); };
    if (mode < 3 && (int)threadIdx.x < R) { int r = threadIdx.x; double2 al = dv(c1[2 * r], c1[2 * r + 1], c1[64 + 2 * r], c1[65 + 2 * r]), om = mode ? dv(c2[2 * r], -c2[2 * r + 1], c2[64 + r], 0.0) : al;
        double2 q = dv(al.x, al.y, om.x, om.y), bt = mode == 2 ? dv(c2[128 + 2 * r], c2[129 + 2 * r], c1[2 * r], c1[2 * r + 1]) : q;
        cf[0][r] = make_float2(al.x, al.y); cf[1][r] = make_float2(om.x, om.y); cf[2][r] = make_float2(bt.x * q.x - bt.y * q.y, bt.x * q.y + bt.y * q.x); }
    __syncthreads(); size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (j >= (size_t)n_c16 * R) return; int r = (int)(j % R); if (act && !act[r]) return;
    size_t o = (j / R) * 2 * R + r; float2 al = cf[0][r], om = cf[1][r], bt = cf[2][r];
    if (mode == 0) { float br = b[o], bi = b[o + R]; out[o] = a[o] - (al.x * br - al.y * bi); out[o + R] = a[o + R] - (al.x * bi + al.y * br); }
    else if (mode == 1) { float pr = a[o], pi = a[o + R], sr = b[o], si = b[o + R], tr = r0[o], ti = r0[o + R];
        out[o] += al.x * pr - al.y * pi + om.x * sr - om.y * si; out[o + R] += al.x * pi + al.y * pr + om.x * si + om.y * sr; out2[o] = sr - (om.x * tr - om.y * ti); out2[o + R] = si - (om.x * ti + om.y * tr); }
    else if (mode == 2) { float pr = out[o] - (om.x * b[o] - om.y * b[o + R]), pi = out[o + R] - (om.x * b[o + R] + om.y * b[o]); out[o] = a[o] + bt.x * pr - bt.y * pi; out[o + R] = a[o + R] + bt.x * pi + bt.y * pr; }
    else if (mode == 3) { out[o] = a[o] - b[o]; out[o + R] = a[o + R] - b[o + R]; } else { out[o] += a[o]; out[o + R] += a[o + R]; } }
static cudaError_t mg_ensure_cws(DiracMgCtx *mg, int R) {
    if (R <= mg->c_cap_R) return cudaSuccess; cudaFree(mg->c_ws); mg->c_ws = nullptr; mg->c_cap_R = 0;
    cudaError_t e = cudaMalloc(&mg->c_ws, ((size_t)8 * mg->cvol * 32 * R + 704) * 4); if (!e) mg->c_cap_R = R; return e; }
// re_e (FP32 [s][24][R]) -> ze_e ~ S^{-1} re_e: z = (P D_c^{-1} P^H (re, 0))_e with D_c^{-1} = coarse BiCGStab (<= coarse_iters matvecs, per-RHS stop at
// ||r_c|| <= 0.12 ||b_c||), then smooth_deg Horner terms z += sum_{j<deg} K^j A_ee^{-1} (re - S z). Caller: mg->g->mtx held, ensure_ws_locked(g, R, true),
// 1 <= R <= 32, ws_r64 dead (2 nf floats: d_tmp, d_res), re/ze disjoint from ws_r64 and from each other. Non-finite coarse scalars -> cudaErrorUnknown.
static cudaError_t mg_vcycle_dev_locked(DiracMgCtx *mg, int R, int coarse_iters, int smooth_deg, const float *d_re_in, float *d_ze_out) {
    DiracGpuCtx *g = mg->g; cudaStream_t st = g->stream; int hv = g->half_vol, cv = mg->cvol, n16 = cv * 16, rt = R <= 8 ? 8 : (R <= 16 ? 16 : 32), grd = (int)(((size_t)hv * rt + 127) / 128);
    cudaError_t e = mg_ensure_cws(mg, R); if (e) return e;
    size_t nc = (size_t)cv * 32 * mg->c_cap_R, nf = (size_t)hv * 24 * R; float *X = mg->c_ws, *Rv = X + nc, *R0 = X + 2 * nc, *P = X + 3 * nc, *V = X + 4 * nc, *S = X + 5 * nc, *T = X + 6 * nc;
    float *d_tmp = (float*)g->ws_r64, *d_res = d_tmp + nf; double *sc = (double*)(X + 8 * nc), h[352], bn2[32]; uint8_t act[32]; int any = 0; // sc: rho | <r0,v> | <s,t> | ||t||^2 | rho_new | ||r||^2
    auto upd = [&](int mode, const float *r0, const float *a, const float *b, float *o, float *o2, int n, const uint8_t *ac) { mg_c_upd_k<<<(unsigned)(((size_t)n * R + 255) / 256), 256, 0, st>>>(n, R, mode, r0, a, b, o, o2, sc, sc + 128, ac); };
    auto dot = [&](const float *a, const float *b, double *od, double *on) { mg_c_dot_k<<<(unsigned)std::min(128, (n16 + 7) / 8), dim3(32, 8), 0, st>>>(n16, R, a, b, od, on); };
    auto capply = [&](const float *x, float *y) { mg_coarse_apply_k<<<cv, 256, 0, st>>>(cv, R, mg->d_dc, mg->d_cfwd, mg->d_cbwd, x, y); };
    auto fetch = [&]() { cudaError_t f = cudaGetLastError(); if (!f) f = cudaMemcpyAsync(h, sc, sizeof(h), cudaMemcpyDeviceToHost, st); return f ? f : cudaStreamSynchronize(st); };
    mg_restrict_e_k<<<cv, dim3(rt, 8), 0, st>>>(mg->bvol, hv, R, mg->d_blk_sites, mg->d_p_h, mg->d_p_sc, d_re_in, R0);
    size_t nb = (size_t)n16 * 8 * R; if ((e = cudaMemsetAsync(X, 0, nb, st)) || (e = cudaMemcpyAsync(Rv, R0, nb, cudaMemcpyDeviceToDevice, st)) || (e = cudaMemcpyAsync(P, R0, nb, cudaMemcpyDeviceToDevice, st))
        || (e = cudaMemsetAsync(sc, 0, 352 * 8, st))) return e;
    dot(R0, R0, sc, sc + 320); if ((e = fetch())) return e; // rho = ||b_c||^2
    for (int r = 0; r < R; ++r) { bn2[r] = h[320 + r]; if (!std::isfinite(bn2[r])) return cudaErrorUnknown; act[r] = bn2[r] > 0.0; any |= act[r]; }
    if (any && coarse_iters >= 2 && (e = cudaMemcpyAsync(g->ws_act, act, R, cudaMemcpyHostToDevice, st))) return e;
    for (int mv = 0; any && mv + 2 <= coarse_iters; mv += 2) {
        if ((e = cudaMemsetAsync(sc + 64, 0, 288 * 8, st))) return e;
        capply(P, V); dot(R0, V, sc + 64, nullptr); upd(0, nullptr, Rv, V, S, nullptr, n16, g->ws_act); // s = r - alpha v
        capply(S, T); dot(S, T, sc + 128, sc + 192); upd(1, T, P, S, X, Rv, n16, g->ws_act); // x += alpha p + omega s, r = s - omega t
        dot(R0, Rv, sc + 256, sc + 320); upd(2, nullptr, Rv, V, P, nullptr, n16, g->ws_act); // p = r + beta (p - omega v)
        if ((e = cudaMemcpyAsync(sc, sc + 256, 64 * 8, cudaMemcpyDeviceToDevice, st)) || (e = fetch())) return e; any = 0;
        for (int r = 0; r < R; ++r) if (act[r]) { if (!std::isfinite(h[320 + r]) || !std::isfinite(h[192 + r]) || !std::isfinite(h[2 * r]) || !std::isfinite(h[2 * r + 1])) return cudaErrorUnknown;
            act[r] = sqrt(h[320 + r]) > 0.12 * sqrt(bn2[r]) && h[192 + r] > 0.0 && hypot(h[128 + 2 * r], h[129 + 2 * r]) > 0.0 && hypot(h[2 * r], h[2 * r + 1]) > 0.0; any |= act[r]; }
        if (any && mv + 4 <= coarse_iters && (e = cudaMemcpyAsync(g->ws_act, act, R, cudaMemcpyHostToDevice, st))) return e; }
    mg_prolong_e_k<<<cv, dim3(rt, 8), 0, st>>>(mg->bvol, hv, R, mg->d_blk_sites, mg->d_p_h, mg->d_p_sc, X, d_ze_out);
    if (smooth_deg > 0) { auto sm = [&](auto tag) { constexpr int RT = decltype(tag)::value;
        auto hop = [&](int par, int mode, const Clover32 *cl, const __half *xi, const float *xs, __half *yo, float *ys, const float *xd, float *yf) {
            hop_fused_mrhs_fp16_k<RT><<<grd, 128, 0, st>>>(hv, par, mode, g->d_links12_h, cl, g->d_fwd, g->d_bwd, g->d_twrap, xi, xs, nullptr, nullptr, yo, ys, xd, yf, R); };
        pack_scaled_fp16_k<RT><<<grd, 128, 0, st>>>(hv, R, d_ze_out, g->ws_hx, g->ws_sx); hop(1, 0, g->d_cl_inv, g->ws_hx, g->ws_sx, g->ws_ht, g->ws_st, nullptr, nullptr);
        hop(0, 1, g->d_cl, g->ws_ht, g->ws_st, nullptr, nullptr, d_ze_out, d_tmp); upd(3, nullptr, d_re_in, d_tmp, d_res, nullptr, hv * 12, nullptr); // d_res = re - S z
        apply_cl_inv_t_k<float, Clover32, RT><<<grd, 128, 0, st>>>(hv, R, g->d_cl_inv, d_res, d_tmp); const float *y = d_tmp; // y0 = A_ee^{-1} (re - S z) stays in d_tmp
        for (int k = 1; k < smooth_deg; ++k, y = d_res) { pack_scaled_fp16_k<RT><<<grd, 128, 0, st>>>(hv, R, y, g->ws_hx, g->ws_sx); // y = y0 + K y -> d_res
            hop(1, 0, g->d_cl_inv, g->ws_hx, g->ws_sx, g->ws_ht, g->ws_st, nullptr, nullptr); hop(0, 3, g->d_cl_inv, g->ws_ht, g->ws_st, nullptr, nullptr, d_tmp, d_res); }
        upd(4, nullptr, y, nullptr, d_ze_out, nullptr, hv * 12, nullptr); };
        if (rt == 8) sm(std::integral_constant<int, 8>{}); else if (rt == 16) sm(std::integral_constant<int, 16>{}); else sm(std::integral_constant<int, 32>{}); }
    return cudaGetLastError(); }
extern "C" {
void dirac_gpu_mg_destroy(DiracMgCtx *mg) {
    if (mg) { cudaFree(mg->d_blk_sites); cudaFree(mg->d_blk_of_id); cudaFree(mg->d_loc_of_id); cudaFree(mg->d_cfwd); cudaFree(mg->d_cbwd); cudaFree(mg->d_p_h); cudaFree(mg->d_p_sc); cudaFree(mg->d_dc); cudaFree(mg->c_ws); delete mg; } }
// 8 random RHS -> full solve (scaled-FP16 mode 4, tol 1e-3, <= setup_iters) -> per-block chiral MGS2 -> D_c. nullptr on bad args, CUDA error or NaN.
DiracMgCtx* dirac_gpu_mg_setup(DiracGpuCtx *ctx, int setup_iters, uint64_t seed, double *out_setup_ms) {
    if (!ctx || setup_iters < 1) return nullptr; std::lock_guard<std::mutex> lk(ctx->mtx); auto t0 = std::chrono::steady_clock::now();
    DiracMgCtx *mg = new DiracMgCtx{}; mg->g = ctx; mg->n_vec = 8; mg->nc = 16; mg->bvol = mg->cvol = 1;
    int d[4] = {ctx->lt, ctx->lx, ctx->ly, ctx->lz}, *bd = mg->bdims, *cd = mg->cdims, hv = ctx->half_vol, cnt[2] = {0, 0}, rk = 0;
    for (int mu = 0; mu < 4; ++mu) { bd[mu] = 2; cd[mu] = d[mu] / bd[mu]; mg->bvol *= bd[mu]; mg->cvol *= cd[mu]; }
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
    if (ok) { // 2-pass inverse-iteration test vectors: D^{-2} b_rand (8 RHS, both parities) for pure near-null modes
        mg_init_tv_k<<<(unsigned)((nv + 255) / 256), 256, 0, st>>>(hv, 8, seed, ctx->ws_be64, ctx->ws_bo64);
        int it1 = std::max(1, setup_iters / 2); rk = solve_full_dev_locked(ctx, 8, 4, 5e-3, it1, nullptr, nullptr, nullptr, nullptr); ok = rk == 0 || rk == 1;
        if (ok && !cudaMemcpyAsync(ctx->ws_be64, ctx->ws_xe64, (nv / 2) * 8, cudaMemcpyDeviceToDevice, st) && !cudaMemcpyAsync(ctx->ws_bo64, ctx->ws_xo64, (nv / 2) * 8, cudaMemcpyDeviceToDevice, st)) {
            rk = solve_full_dev_locked(ctx, 8, 4, 5e-3, setup_iters - it1 + 1, nullptr, nullptr, nullptr, nullptr); ok = rk == 0 || rk == 1; } else ok = false; }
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
// Test hook: h_re [half_vol][24][R] FP32 -> h_ze = M_MG(h_re); out_ms = GPU time of the second (warm) V-cycle. 0 ok, -1 bad args, -2 CUDA error, -3 non-finite.
int dirac_gpu_mg_apply_vcycle_test(DiracMgCtx *mg, int R, int coarse_iters, int smooth_deg, const float *h_re, float *h_ze, double *out_ms) {
    if (!mg || !h_re || !h_ze || R < 1 || R > 32 || coarse_iters < 0 || smooth_deg < 0) return -1; DiracGpuCtx *g = mg->g; std::lock_guard<std::mutex> lk(g->mtx);
    size_t nf = (size_t)g->half_vol * 24 * R; float ms = 0.f; cudaError_t e = ensure_ws_locked(g, R, true); cudaStream_t st = g->stream;
    for (int it = 0; it < 2 && !e; ++it) { if (!(e = cudaMemcpyAsync(g->ws_pool, h_re, nf * 4, cudaMemcpyHostToDevice, st)) && !(e = cudaEventRecord(g->ws_ev0, st)))
        if (!(e = mg_vcycle_dev_locked(mg, R, coarse_iters, smooth_deg, g->ws_pool, g->ws_pool + nf)) && !(e = cudaEventRecord(g->ws_ev1, st)) && !(e = cudaEventSynchronize(g->ws_ev1))) e = cudaEventElapsedTime(&ms, g->ws_ev0, g->ws_ev1); }
    if (!e && !(e = cudaMemcpyAsync(h_ze, g->ws_pool + nf, nf * 4, cudaMemcpyDeviceToHost, st))) e = cudaStreamSynchronize(st);
    if (out_ms) *out_ms = ms; if (e) return e == cudaErrorUnknown ? -3 : -2;
    for (size_t i = 0; i < nf; ++i) if (!std::isfinite(h_ze[i])) return -3; return 0; }
} // extern "C"
