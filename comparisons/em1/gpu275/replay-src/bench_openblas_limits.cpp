// Exercise mixed lane scales and failure handling on the same live workspace.
#include "gpu_engine.hpp"
#include "library_check.hpp"

int main(int argc, char **argv) {
    int degree = std::stoi(argv[1]);
    bool injected = argc == 3;
    libraries();
    constexpr size_t stride = 16 * 8 * 8 * 8 * 24;
    auto op = cpu_new("0x526600", 8, degree == 6 ? 0.15 : -0.33);
    {
        DeviceEngine engine(op, degree);
        Buffer b(stride * 16, true), x(stride * 16, true);
        auto run = [&](bool success) {
            double worst = NAN, time = NAN, parts[9]{};
            int mv = -1, rst = -1, changes = -1;
            int rc = batch(engine.ctx, degree, b.p, x.p, &worst, &mv, &rst, &time, parts, &changes,
                           false);
            std::cout << "rc=" << rc << " calls=" << mv << " changes=" << changes
                      << " worst=" << worst << std::endl;
            if (success)
                check(rc == 0 && changes == int(injected && mv > 0) && good(worst),
                      "failed finite batch");
            else
                check(rc != 0, "accepted NaN");
        };
        source(op, b, "mixed-scale", 7);
        std::fill_n(b.p, stride, 0.);
        for (int j = 1; j < 16; j++)
            for (size_t i = j * stride; i < (j + 1) * stride; i++)
                b.p[i] = std::ldexp(b.p[i], (j == 15 ? 380 : (j == 1 ? -380 : 10 * (j - 8))));
        auto before = fingerprints(b.p, stride);
        for (int rep = 0; rep < 2; rep++) {
            run(true);
            check(fingerprints(b.p, stride) == before, "input mutation");
            check(std::all_of(x.p, x.p + stride, [](double v) { return v == 0.; }), "zero lane");
            double mx = 0.;
            for (int j = 1; j < 16; j++) {
                double err = cpu_check(op, x.p + j * stride, b.p + j * stride);
                check(good(err), "CPU residual");
                mx = std::max(mx, err);
            }
            std::cout << "independent worst=" << mx << std::endl;
            if (rep == 0) {
                double saved = b.p[15 * stride + 5];
                b.p[15 * stride + 5] = NAN;
                run(false);
                b.p[15 * stride + 5] = saved;
            }
        }
        b.zero();
        run(true);
        check(std::all_of(x.p, x.p + x.count, [](double v) { return v == 0.; }), "all zero");
    }
    cpu_free(op);
    std::cout << "LIMITS PASS" << std::endl;
}
