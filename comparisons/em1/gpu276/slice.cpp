#include <dlfcn.h>
#include "device_rival.hpp"
#include "gpu_engine.hpp"
#include "library_check.hpp"
#include "check_slice.hpp"
#include <cublas_v2.h>
#include <memory>

extern "C" {
void form(int, int, int, bool, double *, double *, double *);
void project(cublasHandle_t, int, int, bool, double *, double *, double *, double *, double *);
void read_solution(void *, double *);
}
struct DeviceArray {
    size_t count;
    double *p = nullptr;
    explicit DeviceArray(size_t n) : count(n) {
        if (n)
            cuda_ok(cudaMalloc(&p, n * 8));
    }
    DeviceArray(const DeviceArray &) = delete;
    ~DeviceArray() {
        if (p)
            cuda_ok(cudaFree(p));
    }
};

int main(int argc, char **argv) {
    check(argc == 8, "field n mass method tune|audit|measure output start");
    libraries();
    int n = std::stoi(argv[2]), t0 = std::stoi(argv[7]), v = n * n * n;
    string method = argv[4];
    double mass = std::stod(argv[3]);
    bool rival = method == "MG" || method == "BiCGStab" || method == "GCR";
    bool tune = string(argv[5]) == "tune", audit = tune || string(argv[5]) == "audit";
    if (rival) opt.read();
    std::cout << "VISIT " << argv[1] << " " << n << " " << argv[3] << " " << method
              << " " << argv[5] << " " << t0 << std::endl;
    check((n == 8 || n == 16 || n == 24) && t0 >= 0 && t0 < 2 * n && (audit || string(argv[5]) == "measure") &&
              (rival || method == "GPU8" || method == "GPU6" || method == "GPU12"),
          "bad configuration");
    cudaDeviceProp card{};
    cuda_ok(cudaGetDeviceProperties(&card, 0));
    if (std::getenv("REQUIRE_A100"))
        check(std::strstr(card.name, "A100") != nullptr, "not A100");
    omp_set_dynamic(0);
    auto start = Clock::now();
    auto op = cpu_new(argv[1], n, mass);
    size_t stride = 2 * n * v * 24, len = size_t(2 * n) * 200 * v * 6,
           total = size_t(2 * n) * 800 * 800 * 2;
    std::vector<double> basis(len);
    std::ifstream file("basis" + std::to_string(n), std::ios::binary);
    check(file.read((char *)basis.data(), len * 8) && file.peek() == EOF, "basis size");
    Buffer report(total, true);
    {
        std::unique_ptr<DeviceEngine> bi;
        std::unique_ptr<Engine> q;
        if (rival) {
            q = std::make_unique<Engine>(argc, argv, op, stride, method, opt.width, mass, n == 8);
            q->solver.verbosity = q->solver.verbosity_precondition = QUDA_SILENT;
            q->solver.input_location = q->solver.output_location = QUDA_CUDA_FIELD_LOCATION;
            // The earlier parameter dump is for MatQuda's host-side contract check.
            std::cout << "RESIDENT input=" << q->solver.input_location
                      << " output=" << q->solver.output_location << std::endl;
        } else
            bi = std::make_unique<DeviceEngine>(op, std::stoi(method.substr(3)));
        DeviceArray b(rival ? stride * 16 : 0), x(rival ? stride * 16 : 0), V(len), T(total),
            scratch(6 * v * 64);
        double *p[4] = {b.p, nullptr, x.p, nullptr};
        if (bi)
            std::copy_n(bi->buf, 4, p);
        cuda_ok(cudaMemcpy(V.p, basis.data(), len * 8, cudaMemcpyHostToDevice));
        cublasHandle_t handle;
        check(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cuBLAS");
        auto tile = [&](int first) {
            form(n, t0, first, rival, p[0], p[1], V.p);
            auto result = rival ? q->run(b, x) : bi->solve();
            project(handle, n, first, rival, p[2], p[3], V.p, scratch.p, T.p);
            return result;
        };
        cuda_ok(cudaDeviceSynchronize());
        double setup = elapsed(start);
        // Use the same four spin sectors for every tuning profile. Train a
        // fresh Bismuth plan after warming, including the teacher in tile zero.
        auto index = [&](int k) { return tune ? (k % 4) * 13 : k; };
        const int count = tune ? 12 : 50;
        auto warm = Clock::now();
        // QUDA does not reload cache files in the local tuning-disabled smoke.
        // Prime all smoke tiles in-process. Production audits prime the cache
        // for the next process; both production contenders warm one tile.
        const int primers = tune ? 4 : (n == 8 && !audit && rival ? count : 1);
        for (int k = 0; k < primers; ++k)
            tile(index(k) * 16);
        double warm_ms = elapsed(warm);
        auto cache = rival ? quda::getTuneCache().size() : 0;
        std::unique_ptr<Buffer> source, answer;
        if (audit) {
            source = std::make_unique<Buffer>(stride * 16, true);
            answer = std::make_unique<Buffer>(stride * 16, true);
        }
        std::array<Results, 50> log;
        auto boundary = reinterpret_cast<void(*)(void*,bool)>(dlsym(RTLD_DEFAULT,"replay_boundary"));
        if (bi && boundary) boundary(bi->ctx,true);
        double projection_error = 0;
        auto t = Clock::now();
        double tile_sum = 0;
        for (int visit = 0; visit < count; ++visit) {
            int k = index(visit);
            auto before = Clock::now();
            log[visit] = tile(k * 16);
            double cost = elapsed(before);
            tile_sum += cost;
            if (tune)
                std::cout << "SAMPLE " << visit << " " << k << " " << std::setprecision(17)
                          << cost << std::endl;
            if (audit) {
                if (rival)
                    cuda_ok(cudaMemcpy(answer->p, x.p, stride * 16 * 8, cudaMemcpyDeviceToHost));
                else
                    read_solution(bi->ctx, answer->p);
                for (int s = 0; s < 2 * n; ++s) {
                    size_t off = (size_t(s) * 800 + k * 16) * 1600;
                    cuda_ok(cudaMemcpy(report.p + off, T.p + off, 16 * 1600 * 8,
                                       cudaMemcpyDeviceToHost));
                }
                projection_error =
                    std::max(projection_error, validate_tile(op, n, t0, k * 16, basis.data(),
                                                             *answer, *source, report.p));
            }
        }
        if (!tune) cuda_ok(cudaMemcpy(report.p, T.p, total * 8, cudaMemcpyDeviceToHost));
        cuda_ok(cudaDeviceSynchronize());
        double ms = tune ? tile_sum : elapsed(t);
        if (bi && boundary) boundary(bi->ctx,false);
        if (rival && !audit)
            check(cache == quda::getTuneCache().size(), "scored tuning miss");
        for (int k = 0; k < count; ++k)
            std::cout << "TILE {\"k\":" << k << log[k].details << "}\n";
        check(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS, "cuBLAS destroy");
        std::cout << std::setprecision(17) << "SLICE {\"audit\":" << audit << ",\"ms\":" << ms
                  << ",\"setup\":" << setup << ",\"warm_ms\":" << warm_ms << ",\"projection_error\":" << projection_error
                  << "}\n";
    }
    cpu_free(op);
    if (tune) {
        std::cout << "TUNE COMPLETE" << std::endl;
        return 0;
    }
    check(std::all_of(report.p, report.p + total, [](double x) { return std::isfinite(x); }),
          "bad table");
    std::ofstream out(argv[6], std::ios::binary);
    out.write((char *)report.p, total * 8);
    out.close();
    check(bool(out), "write report");
    std::cout << "SLICE COMPLETE" << std::endl;
}
