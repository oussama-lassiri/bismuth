#include "common.hpp"
extern "C" {
void *upload(void *);
void dirac_gpu_destroy(void *);
int dirac_gpu_solve_full_f64(void *, int, int, double, int, const double *, const double *,
                             double *, double *, double *, int *, int *, double *);
#ifdef TIMED
void timer_init();
void timer_free();
int timer_get(double *);
#endif
}

// Each worker owns complete rows in the interleaved layout. No adjacent lane writers.
static void convert(double *canonical, double *native, size_t n, bool pack, bool parallel) {
#pragma omp parallel for num_threads(16) schedule(static) if (parallel)
    for (size_t k = 0; k < n; k += 32) {
        for (int j = 0; j < lanes; j++) {
            for (size_t i = k; i < k + 32; i++) {
                if (pack)
                    native[i * lanes + j] = canonical[j * n + i];
                else
                    canonical[j * n + i] = native[i * lanes + j];
            }
        }
    }
}

struct Engine {
    size_t n;
    void *ctx;
    Clock::time_point alloc_start = Clock::now();
    Buffer in, out;
    double native_ms = elapsed(alloc_start);
    bool parallel;
    Engine(void *op, size_t stride, bool pin, bool par, bool smoke)
        : n(stride), ctx(upload(op)), in(n * lanes, pin), out(n * lanes, pin), parallel(par) {
        check(n % 32 == 0, "transpose alignment");
#ifdef TIMED
        timer_init();
#endif
        if (smoke) {
            for (size_t k = 0; k < n * lanes; k++)
                in.p[k] = double(k + 1);
            convert(in.p, out.p, n, true, parallel);
            for (size_t k = 0; k < n * lanes; k++)
                check(out.p[k] == double((k % 16) * n + k / 16 + 1), "incorrect lane");
            in.zero();
            convert(in.p, out.p, n, false, parallel);
            for (size_t k = 0; k < n * lanes; k++)
                check(in.p[k] == double(k + 1), "round trip");
        }
    }
    void copy_test() {
        double *gpu;
        size_t bytes = n * lanes * sizeof(double);
        cuda_ok(cudaMalloc(&gpu, bytes));
        auto t = Clock::now();
        cuda_ok(cudaMemcpy(gpu, in.p, bytes, cudaMemcpyHostToDevice));
        cuda_ok(cudaDeviceSynchronize());
        double up = elapsed(t);
        t = Clock::now();
        cuda_ok(cudaMemcpy(out.p, gpu, bytes, cudaMemcpyDeviceToHost));
        cuda_ok(cudaDeviceSynchronize());
        double down = elapsed(t);
        cuda_ok(cudaFree(gpu));
        check(std::memcmp(in.p, out.p, bytes) == 0, "copy mismatch");
        std::cout << "COPY bytes=" << bytes << " upload_ms=" << up << " download_ms=" << down
                  << std::endl;
    }
    Results run(Buffer &b, Buffer &x) {
        Results r;
        auto t = Clock::now();
        auto start = t;
        convert(b.p, in.p, n, true, parallel);
        r.pack = elapsed(t);
        double worst = NAN, internal = NAN;
        int mv = -1, rst = -1;
        size_t half = 8 * n;
        t = Clock::now();
        int rc = dirac_gpu_solve_full_f64(ctx, 16, 4, target, 1500, in.p, in.p + half, out.p,
                                          out.p + half, &worst, &mv, &rst, &internal);
        cuda_ok(cudaDeviceSynchronize());
        r.api = elapsed(t);
        check(rc == 0 && good(worst) && mv > 0 && rst >= 0 && std::isfinite(internal),
              "Poly8 rc=" + std::to_string(rc) + " mv=" + std::to_string(mv));
        t = Clock::now();
        convert(x.p, out.p, n, false, parallel);
        r.unpack = elapsed(t);
        r.delivery = elapsed(start);
        std::ostringstream info;
        info << std::setprecision(17) << ",\"native_alloc_ms\":" << native_ms << ",\"rc\":" << rc
             << ",\"internal_ms\":" << internal << ",\"worst\":" << worst << ",\"mv\":" << mv
             << ",\"rst\":" << rst;
#ifdef TIMED
        std::array<double, 8> times;
        int switches = timer_get(times.data());
        info << ",\"events\":" << numbers(times) << ",\"switches\":" << switches
             << ",\"uncovered_ms\":"
             << r.api - std::accumulate(times.begin(), times.begin() + 6, 0.);
#endif
        r.details = info.str();
        return r;
    }
    ~Engine() {
#ifdef TIMED
        timer_free();
#endif
        dirac_gpu_destroy(ctx);
    }
};
