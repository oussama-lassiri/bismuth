#pragma once
#include "common.hpp"
extern "C" {
void *upload(void *);
void dirac_gpu_destroy(void *);
void workspace(void *, double **);
void roundtrip(void *, double *, double *);
void profiler(bool);
int batch(void *, int, const double *, double *, double *, int *, int *, double *, double *, int *,
          bool);
}

struct DeviceEngine {
    void *ctx;
    double *buf[4];
    int degree;
    DeviceEngine(void *op, int length) : ctx(upload(op)), degree(length) {
        workspace(ctx, buf);
        profiler(true);
    }
    DeviceEngine(const DeviceEngine &) = delete;
    ~DeviceEngine() {
        profiler(false);
        dirac_gpu_destroy(ctx);
    }
    Results solve(const double *b = nullptr, double *x = nullptr, bool folded = false) {
        int mv = 0, rst = 0, changes = 0;
        double worst = NAN, inner = NAN;
        std::array<double, 9> parts{};
        auto t = Clock::now();
        int rc =
            batch(ctx, degree, b, x, &worst, &mv, &rst, &inner, parts.data(), &changes, folded);
        Results r;
        r.api = r.delivery = elapsed(t);
        check(!rc && good(worst) && mv > 0 && rst > 0 && std::isfinite(inner) && inner > 0,
              "GPU solve or full equation check failed");
        std::ostringstream s;
        s << std::setprecision(17) << ",\"mv\":" << mv << ",\"rst\":" << rst
          << ",\"worst\":" << worst << ",\"rc\":" << rc << ",\"internal_ms\":" << inner
          << ",\"switches\":" << changes << ",\"degree\":" << degree << ",\"folded\":" << folded;
#ifdef PROFILE
        s << ",\"parts\":" << numbers(parts);
#endif
        r.details = s.str();
        return r;
    }
};
