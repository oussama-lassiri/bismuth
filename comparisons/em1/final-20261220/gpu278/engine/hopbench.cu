// Compare the released Duet hop with Duet2 on a synthetic field of any size: same start vector, same update, same clock.
// hopbench LT N pairs chunks[,chunks...]
#include "device.cu"
#include "duet2.cuh"
#include <vector>
#include <random>
#include <algorithm>
#include <string>
#include <sstream>
#include <numeric>
template<class T> T *dev(size_t n) { T *p; gpu_ok(cudaMalloc(&p, n*sizeof(T))); return p; }
template<class T> void put(T *d, const std::vector<T> &h) { gpu_ok(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice)); }
int main(int argc, char **argv) {
    int lt = atoi(argv[1]), n = atoi(argv[2]), pairs = atoi(argv[3]), h = lt*n*n*n/2;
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
    auto x = dev<float4>(size_t(h)*48), y = dev<float4>(size_t(h)*48);
    auto xs = dev<float>(size_t(h)*16), ys = dev<float>(size_t(h)*16);
    { std::vector<float> hb(nf); std::mt19937 g(7); for (auto &f : hb) f = float(g())/4294967296.f - .5f; put(b, hb); }
    int grid = (size_t(h)*16+127)/128;
    const float a = 2.2f;
    std::vector<float> keep(nf); std::vector<double> got(nf);
    auto x64 = dev<double>(nf); auto B = dev<float4>(size_t(h)*48); auto bs = dev<float>(size_t(h)*16);
    auto time = [&](auto f) { f(); gpu_ok(cudaDeviceSynchronize()); double best = 1e9;
        for (int i = 0; i < 3; ++i) { auto t = std::chrono::steady_clock::now(); f(); gpu_ok(cudaGetLastError()); gpu_ok(cudaDeviceSynchronize());
            best = std::min(best, std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()); }
        return best; };
    int hops = 2*pairs-1;
    {
        auto X = (__half2*)x, Y = (__half2*)y;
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
        printf("old            ms/K %.4f  ns/lane-site-K %.5f\n", ms/hops, ms/hops*1e6/(16.*v));
    }
    auto L = dev<float4>(18*v); auto C = dev<float4>(9*v); auto N = dev<int4>(3*v); auto ord = dev<int>(v);
    std::istringstream list(argv[4]);
    for (std::string item; std::getline(list, item, ',');) {
        int cz = std::stoi(item), q[2] = {};
        for (int k = 0; k < cz; ++k) for (int t = 0; t < lt; ++t) for (int z = k*n/cz; z < (k+1)*n/cz; ++z)
            for (int yy = 0; yy < n; ++yy) for (int xx = 0; xx < n; ++xx) { int p = (t+xx+yy+z)&1; order[p*size_t(h)+q[p]++] = at(t,xx,yy,z); }
        put(ord, order);
        tables2<<<(v+255)/256,256>>>(h, ord, dl, dc, df, db, dw, L, C, N);
        Hop2 even{L, C, N}, odd{L+18*size_t(h), C+9*size_t(h), N+3*size_t(h)};
        auto run = [&] {
            cudaMemsetAsync(x64, 0, nf*8, 0); pack2<<<grid,128>>>(h, b, B, bs);
            cudaMemcpyAsync(x, B, size_t(h)*768, cudaMemcpyDeviceToDevice, 0); cudaMemcpyAsync(xs, bs, size_t(h)*64, cudaMemcpyDeviceToDevice, 0);
            for (int i = 0; i < hops-1; ++i) {
                hop2<PLAIN><<<grid,128>>>(h, odd, x, xs, y, ys, nullptr, nullptr, a);
                if (i&1) hop2<PLUS><<<grid,128>>>(h, even, y, ys, x, xs, B, bs, a);
                else hop2<MIX><<<grid,128>>>(h, even, y, ys, x, xs, nullptr, nullptr, a);
            }
            hop2<PLAIN><<<grid,128>>>(h, odd, x, xs, y, ys, nullptr, nullptr, a);
            last2<false><<<grid,128>>>(h, even, y, ys, x, xs, x64, a);
        };
        double ms = time(run);
        gpu_ok(cudaMemcpy(got.data(), x64, nf*8, cudaMemcpyDeviceToHost));
        double e = 0, m = 0;
        for (size_t s = 0; s < size_t(h); s += 7) for (int r = 0; r < 16; ++r) for (int i = 0; i < 24; ++i) {
            double o = keep[(24*s+i)*16+r], w = got[(24*s+i)*16+r]; e += (o-w)*(o-w); m += o*o; }
        printf("new chunks %-3d ms/K %.4f  ns/lane-site-K %.5f  relative difference %.2e\n", cz, ms/hops, ms/hops*1e6/(16.*v), sqrt(e/m));
    }
}
