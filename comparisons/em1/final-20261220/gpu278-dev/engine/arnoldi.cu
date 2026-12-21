// Full Arnoldi on K for one LapH column (or white noise): the Krylov lower bound and H for offline polynomial design.
// arnoldi GAUGE N MASS BASIS T0 COL m out.bin    (COL < 0: white noise)
#include "device2.cu"
#include "common.hpp"
extern "C" void *upload(void *);
#include <complex>
#include "check_slice.hpp"
#include <random>
int main(int argc, char **argv) {
    int n = atoi(argv[2]), t0 = atoi(argv[5]), col = atoi(argv[6]), m = atoi(argv[7]);
    void *op = cpu_new(argv[1], n, std::stod(argv[3]));
    auto g = (DiracGpuCtx *)upload(op);
    int h = g->half_vol, grid = (h+127)/128, red = 336;
    size_t nf = size_t(h)*24, v = size_t(n)*n*n;
    std::vector<float> be(nf), bo(nf);
    if (col >= 0) {
        std::vector<double> s(v*6);
        std::ifstream in(argv[4], std::ios::binary);
        in.seekg(std::streamoff(size_t(t0)*200 + col%200)*std::streamoff(v*48));
        in.read((char *)s.data(), v*48);
        for (size_t i = 0; i < v; ++i) for (int k = 0; k < 6; ++k) {
            size_t id = site_of(n, t0, i);
            auto &b = id < size_t(h) ? be : bo;
            b[(6*(col/200)+k)*size_t(h) + id%h] = float(s[i*6+k]);
        }
    } else { std::mt19937 r(1); std::normal_distribution<float> d; for (auto &f : be) f = d(r); }
    float *V, *T, *O;
    gpu_ok(cudaMalloc(&V, nf*4*(m+1))); gpu_ok(cudaMalloc(&T, nf*4)); gpu_ok(cudaMalloc(&O, nf*4));
    double *dot; gpu_ok(cudaMalloc(&dot, 24));
    auto hop = [&](int par, const float *x, float *y) { hop_fused_mrhs_k<float, Clover32, 1><<<grid,128>>>(h, par, 0, g->d_links12, g->d_cl_inv, g->d_fwd, g->d_bwd, g->d_twrap, x, nullptr, y, 1); };
    cublasHandle_t cb; cublasCreate(&cb);
    // b = A_ee^-1 (b_e - D_eo A_oo^-1 b_o)
    gpu_ok(cudaMemcpy(V, be.data(), nf*4, cudaMemcpyHostToDevice)); gpu_ok(cudaMemcpy(O, bo.data(), nf*4, cudaMemcpyHostToDevice));
    apply_cl_inv_t_k<float, Clover32, 1><<<grid,128>>>(h, 1, g->d_cl_inv + h, O, T);
    float one = 1, minus = -1;
    apply_cl_inv_t_k<float, Clover32, 1><<<grid,128>>>(h, 1, g->d_cl_inv, V, O);
    hop(0, T, V);
    cublasSscal(cb, nf, &minus, V, 1); cublasSaxpy(cb, nf, &one, O, 1, V, 1);
    int half = nf;
    auto cdot = [&](const float *a, const float *b) { // <a,b> complex over SoA: component k even = re, k odd = im
        double z[2];
        cudaMemset(dot, 0, 24);
        dot_coal_mrhs_k<1><<<red,256>>>(h, 1, a, b, dot, nullptr);
        gpu_ok(cudaMemcpy(z, dot, 16, cudaMemcpyDeviceToHost));
        return std::complex<double>(z[0], z[1]);
    };
    auto axpy = [&](std::complex<double> c, const float *x, float *y) { // y += c x
        for (int k = 0; k < 12; ++k) {
            float re = c.real(), im = c.imag(), mi = -im;
            const float *xr = x + size_t(2*k)*h, *xi = xr + h; float *yr = y + size_t(2*k)*h, *yi = yr + h;
            cublasSaxpy(cb, h, &re, xr, 1, yr, 1); cublasSaxpy(cb, h, &mi, xi, 1, yr, 1);
            cublasSaxpy(cb, h, &re, xi, 1, yi, 1); cublasSaxpy(cb, h, &im, xr, 1, yi, 1);
        }
    };
    double beta = sqrt(cdot(V, V).real()); float inv = 1/beta; cublasSscal(cb, nf, &inv, V, 1);
    std::vector<std::complex<double>> H((m+1)*m);
    for (int j = 0; j < m; ++j) {
        float *w = V + nf*(j+1);
        hop(1, V + nf*j, T); hop(0, T, w);
        for (int pass = 0; pass < 2; ++pass) for (int i = 0; i <= j; ++i) { auto c = cdot(V + nf*i, w); H[i*m+j] += c; axpy(-c, V + nf*i, w); }
        double s = sqrt(cdot(w, w).real()); H[(j+1)*m+j] = s; inv = 1/s; cublasSscal(cb, nf, &inv, w, 1);
    }
    std::ofstream(argv[8], std::ios::binary).write((char *)H.data(), H.size()*16);
    printf("beta %.6g m %d\n", beta, m);
}
