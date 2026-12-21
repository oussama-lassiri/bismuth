// hoplab LT N pairs chunks : time variants of the Duet2 half-step on a synthetic field in temporal gauge
// (time links are the identity except on the last time slice). Same start vector, same update, same clock for all.
// With -DCOMET the half-step comes from the Comet header (8-bit spinors); then base, self and copy are timed, and
// lean8, the lean arithmetic on Comet's storage (lean8.cuh), with its own self row.
#include "device.cu"
#include "duet2.cuh"
#ifdef COMET
#include "lean8.cuh"
typedef uint2 SP;
__global__ void pack2(int sites, const float *x, SP *p, float *sc) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, s = tid/16, r = tid%16;
    if (s >= sites) return;
    float a[24];
    #pragma unroll
    for (int k = 0; k < 24; ++k) a[k] = x[(24*s+k)*16+r];
    store2(a, top(a), 1.f, p + 48*s + r, sc + tid);
}
#else
typedef float4 SP;
#include "lab.cuh"
#endif
// Memory floor: move one spinor and its scale, nothing else.
__global__ void copyL(int sites, const int4 *__restrict__ nb, const SP *__restrict__ x, const float *__restrict__ xs,
                      SP *__restrict__ y, float *__restrict__ ys) {
    int tid = blockIdx.x*blockDim.x + threadIdx.x, q = tid/16, r = tid%16;
    if (q >= sites) return;
    int s = __ldg(reinterpret_cast<const int *>(nb + 3*q + 2));
    #pragma unroll
    for (int g = 0; g < 3; ++g) y[48*s + r + 16*g] = __ldg(x + 48*s + r + 16*g);
    ys[16*s + r] = __ldg(xs + 16*s + r);
}
#include <vector>
#include <random>
#include <algorithm>
#include <string>
#include <chrono>
template<class T> T *dev(size_t n) { T *p; gpu_ok(cudaMalloc(&p, n*sizeof(T))); return p; }
template<class T> void put(T *d, const std::vector<T> &h) { gpu_ok(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice)); }
#ifndef COMET
template<int var, int unit>
void stepL(int mode, int grid, int h, HopL op, const float4 *x, const float *xs, float4 *y, float *ys, const float4 *B, const float *bs, float a) {
    if (mode == PLAIN) hopL<PLAIN, var, unit><<<grid,128>>>(h, op, x, xs, y, ys, nullptr, nullptr, a);
    else if (mode == MIX) hopL<MIX, var, unit><<<grid,128>>>(h, op, x, xs, y, ys, nullptr, nullptr, a);
    else hopL<PLUS, var, unit><<<grid,128>>>(h, op, x, xs, y, ys, B, bs, a);
}
#endif
int main(int argc, char **argv) {
    int lt = atoi(argv[1]), n = atoi(argv[2]), pairs = atoi(argv[3]), cz = atoi(argv[4]), h = lt*n*n*n/2;
    size_t v = 2*size_t(h);
    std::vector<__half> links(v*48);
    std::vector<Clover32> inv(v);
    std::vector<int> fwd(v*4), bwd(v*4), order(v);
    std::vector<uint8_t> wraps(v);
    auto at = [&](int t, int x, int y, int z) { return (((t*n+z)*n+y)*n+x)>>1; };
    #pragma omp parallel for num_threads(8)
    for (int t = 0; t < lt; ++t) {
        std::mt19937 g(t + 1);
        std::normal_distribution<float> d;
        for (int z = 0; z < n; ++z) for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
            size_t id = ((t+x+y+z)&1)*size_t(h) + at(t,x,y,z);
            int c[4] = {t,x,y,z}, e[4] = {lt,n,n,n};
            for (int mu = 0; mu < 4; ++mu) {
                int p[4] = {t,x,y,z}, m[4] = {t,x,y,z};
                p[mu] = (c[mu]+1)%e[mu]; m[mu] = (c[mu]+e[mu]-1)%e[mu];
                fwd[4*id+mu] = at(p[0],p[1],p[2],p[3]); bwd[4*id+mu] = at(m[0],m[1],m[2],m[3]);
                float a[12]; for (auto &f : a) f = d(g);
                float na = 0; for (int i = 0; i < 6; ++i) na += a[i]*a[i];
                for (int i = 0; i < 6; ++i) a[i] /= sqrtf(na);
                float re = 0, im = 0;
                for (int i = 0; i < 3; ++i) { re += a[2*i]*a[6+2*i] + a[2*i+1]*a[7+2*i]; im += a[2*i]*a[7+2*i] - a[2*i+1]*a[6+2*i]; }
                for (int i = 0; i < 3; ++i) { float r = a[2*i], s = a[2*i+1]; a[6+2*i] -= re*r - im*s; a[7+2*i] -= re*s + im*r; }
                na = 0; for (int i = 6; i < 12; ++i) na += a[i]*a[i];
                for (int i = 6; i < 12; ++i) a[i] /= sqrtf(na);
                if (mu == 0 && t != lt-1) { for (auto &f : a) f = 0; a[0] = a[8] = 1; }
                for (int i = 0; i < 12; ++i) links[(id*4+mu)*12+i] = __float2half(a[i]);
            }
            for (int b = 0; b < 2; ++b) {
                for (int i = 0; i < 6; ++i) inv[id].d[b][i] = .27f + .02f*d(g);
                for (int i = 0; i < 15; ++i) for (int j = 0; j < 2; ++j) inv[id].u[b][i][j] = .02f*d(g);
            }
            wraps[id] = (t==lt-1) | ((t==0)<<1);
        }
    }
    auto dl = dev<__half>(links.size()); put(dl, links);
    auto dc = dev<Clover32>(v); put(dc, inv);
    auto dch = dev<Clover16>(v); pack_cl16_k<<<(v+255)/256,256>>>(dc, dch, v);
    auto df = dev<int>(4*v), db = dev<int>(4*v); put(df, fwd); put(db, bwd);
    auto dw = dev<uint8_t>(v); put(dw, wraps);
    size_t nf = size_t(h)*384;
    auto b = dev<float>(nf), sum = dev<float>(nf);
    auto x = dev<SP>(size_t(h)*48), y = dev<SP>(size_t(h)*48);
    auto xs = dev<float>(size_t(h)*16), ys = dev<float>(size_t(h)*16);
    { std::vector<float> hb(nf); std::mt19937 g(7); for (auto &f : hb) f = float(g())/4294967296.f - .5f; put(b, hb); }
    int grid = (size_t(h)*16+127)/128;
    const float a = 2.2f;
    std::vector<float> keep(nf); std::vector<double> got(nf), ref;
    auto x64 = dev<double>(nf); auto B = dev<SP>(size_t(h)*48); auto bs = dev<float>(size_t(h)*16);
    auto time = [&](auto f) { f(); gpu_ok(cudaDeviceSynchronize()); double best = 1e9;
        for (int i = 0; i < 5; ++i) { auto t = std::chrono::steady_clock::now(); f(); gpu_ok(cudaGetLastError()); gpu_ok(cudaDeviceSynchronize());
            best = std::min(best, std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()); }
        return best; };
    int hops = 2*pairs-1;
    {
        auto X = dev<__half2>(size_t(h)*192), Y = dev<__half2>(size_t(h)*192);
        auto run = [&] {
            cudaMemsetAsync(sum, 0, nf*4, 0); duet_pack<<<grid,128>>>(h, b, X, xs);
            for (int i = 0; i < hops; ++i) {
                duet_hop<1><<<grid,128>>>(h, dl, dch, df, db, dw, X, xs, Y, ys, nullptr, a);
                if (i&1) duet_hop<0><<<grid,128>>>(h, dl, dch, df, db, dw, Y, ys, X, xs, nullptr, a);
                else duet_hop<0,true><<<grid,128>>>(h, dl, dch, df, db, dw, Y, ys, X, xs, sum, a);
            }
        };
        double ms = time(run);
        gpu_ok(cudaMemcpy(keep.data(), sum, nf*4, cudaMemcpyDeviceToHost));
        printf("%-10s ms/K %.4f  ns/lane-site-K %.5f\n", "duet1", ms/hops, ms/hops*1e6/(16.*v));
        cudaFree(X); cudaFree(Y);
    }
    auto L = dev<float4>(18*v); auto C = dev<float4>(9*v); auto N = dev<int4>(3*v), Nself = dev<int4>(3*v); auto ord = dev<int>(v);
#ifndef COMET
    auto P = dev<float4>(40*v);
#endif
    int q[2] = {};
    for (int k = 0; k < cz; ++k) for (int t = 0; t < lt; ++t) for (int z = k*n/cz; z < (k+1)*n/cz; ++z)
        for (int yy = 0; yy < n; ++yy) for (int xx = 0; xx < n; ++xx) { int p = (t+xx+yy+z)&1; order[p*size_t(h)+q[p]++] = at(t,xx,yy,z); }
    put(ord, order);
    tables2<<<(v+255)/256,256>>>(h, ord, dl, dc, df, db, dw, L, C, N);
#ifndef COMET
    expandL<<<(v+255)/256,256>>>(int(v), L, P);
#endif
    {
        std::vector<int4> nb(3*v);
        gpu_ok(cudaMemcpy(nb.data(), N, 3*v*sizeof(int4), cudaMemcpyDeviceToHost));
        int slice = n*n*n/2;
        for (size_t t = 0; t < v; ++t) { int s = nb[3*t+2].x, tt = s/slice; nb[3*t+2].y = (tt == lt-1) | ((tt == 0) << 1); }
        put(N, nb);
        for (size_t t = 0; t < v; ++t) { int s = nb[3*t+2].x; nb[3*t] = nb[3*t+1] = make_int4(s, s, s, s); }
        put(Nself, nb);
    }
    size_t H = size_t(h);
    Hop2 even{L, C, N}, odd{L+18*H, C+9*H, N+3*H}, evenS{L, C, Nself}, oddS{L+18*H, C+9*H, Nself+3*H};
#ifndef COMET
    HopL evenL{L, P, C, N}, oddL{L+18*H, P+40*H, C+9*H, N+3*H};
#endif
    auto begin = [&](int wide) {
        cudaMemsetAsync(x64, 0, nf*8, 0);
#ifndef COMET
        if (wide == 2) { pack3<<<grid,128>>>(h, b, B, bs); ones<<<grid,128>>>(h*16, ys); }
        else if (wide) packL<8192><<<grid,128>>>(h, b, B, bs); else
#endif
        pack2<<<grid,128>>>(h, b, B, bs);
        cudaMemcpyAsync(x, B, H*48*sizeof(SP), cudaMemcpyDeviceToDevice, 0); cudaMemcpyAsync(xs, bs, H*64, cudaMemcpyDeviceToDevice, 0);
    };
    auto sequence = [&](int wide, const Hop2 &o, const Hop2 &e, auto step) {
        (void)o;
        begin(wide);
        for (int i = 0; i < hops-1; ++i) { step(PLAIN, true, x, xs, y, ys); step((i&1) ? PLUS : MIX, false, y, ys, x, xs); }
        step(PLAIN, true, x, xs, y, ys);
        last2<false><<<grid,128>>>(h, e, y, ys, x, xs, x64, a);
    };
    auto report = [&](const char *name, double ms, bool check) {
        printf("%-10s ms/K %.4f  ns/lane-site-K %.5f", name, ms/hops, ms/hops*1e6/(16.*v));
        if (check) {
            gpu_ok(cudaMemcpy(got.data(), x64, nf*8, cudaMemcpyDeviceToHost));
            double e = 0, m = 0, far = 0;
            for (size_t s = 0; s < H; s += 7) for (int r = 0; r < 16; ++r) for (int i = 0; i < 24; ++i) {
                double o = keep[(24*s+i)*16+r], w = got[(24*s+i)*16+r]; e += (o-w)*(o-w); m += o*o; }
            printf("  against duet1 %.2e", sqrt(e/m));
            if (ref.empty()) ref = got;
            else { for (size_t i = 0; i < nf; ++i) far = std::max(far, fabs(got[i]-ref[i])); printf("  largest gap to base %.3e", far); }
        }
        printf("\n"); fflush(stdout);
    };
    auto released = [&](const Hop2 &o, const Hop2 &e) { return [&, o, e](int mode, bool isodd, const SP *in, const float *ins, SP *out, float *outs) {
        if (mode == PLAIN) hop2<PLAIN><<<grid,128>>>(h, isodd ? o : e, in, ins, out, outs, nullptr, nullptr, a);
        else if (mode == MIX) hop2<MIX><<<grid,128>>>(h, e, in, ins, out, outs, nullptr, nullptr, a);
        else hop2<PLUS><<<grid,128>>>(h, e, in, ins, out, outs, B, bs, a); }; };
    report("base", time([&] { sequence(0, odd, even, released(odd, even)); }), true);
#ifndef COMET
    #define LAB(var, unit) [&](int mode, bool isodd, const float4 *in, const float *ins, float4 *out, float *outs) { \
        stepL<var, unit>(mode, grid, h, isodd ? oddL : evenL, in, ins, out, outs, B, bs, a); }
    report("lab", time([&] { sequence(0, odd, even, LAB(0, 16384)); }), true);
    report("tg", time([&] { sequence(0, odd, even, LAB(TG, 16384)); }), true);
    report("packed", time([&] { sequence(1, odd, even, LAB(PACKED, 8192)); }), true);
    report("packed+tg", time([&] { sequence(1, odd, even, LAB(PACKED|TG, 8192)); }), true);
    #define LEAN(tg, O, E) [&](int mode, bool isodd, const float4 *in, const float *, float4 *out, float *) { \
        const Hop2 &o = isodd ? O : E; \
        if (mode == PLAIN) hop3<PLAIN, tg><<<grid,128>>>(h, o, in, out, nullptr, a); \
        else if (mode == MIX) hop3<MIX, tg><<<grid,128>>>(h, o, in, out, nullptr, a); \
        else hop3<PLUS, tg><<<grid,128>>>(h, o, in, out, B, a); }
    report("lean", time([&] { sequence(2, odd, even, LEAN(false, odd, even)); }), true);
    report("lean+tg", time([&] { sequence(2, odd, even, LEAN(true, odd, even)); }), true);
    report("lean-self", time([&] { sequence(2, oddS, evenS, LEAN(false, oddS, evenS)); }), false);
#endif
#ifdef COMET
    auto combined = [&](const Hop2 &o, const Hop2 &e) { return [&, o, e](int mode, bool isodd, const SP *in, const float *ins, SP *out, float *outs) {
        if (mode == PLAIN) hop8<PLAIN><<<grid,128>>>(h, isodd ? o : e, in, ins, out, outs, nullptr, nullptr, a);
        else if (mode == MIX) hop8<MIX><<<grid,128>>>(h, e, in, ins, out, outs, nullptr, nullptr, a);
        else hop8<PLUS><<<grid,128>>>(h, e, in, ins, out, outs, B, bs, a); }; };
    report("lean8", time([&] { sequence(0, odd, even, combined(odd, even)); }), true);
    report("lean8-self", time([&] { sequence(0, oddS, evenS, combined(oddS, evenS)); }), false);
#endif
    report("self", time([&] { sequence(0, oddS, evenS, released(oddS, evenS)); }), false);
    report("copy", time([&] { sequence(0, odd, even, [&](int, bool isodd, const SP *in, const float *ins, SP *out, float *outs) {
        copyL<<<grid,128>>>(h, (isodd ? odd : even).nb, in, ins, out, outs); }); }), false);
}
