#pragma once
#include "common.hpp"
#include <complex>

// Independent x-fastest checkerboard site index. The vector basis uses z-fastest xyz.
static int site_of(int n, int t, int xyz) {
    int x = xyz / (n * n), y = (xyz / n) % n, z = xyz % n;
    return (((t * n + z) * n + y) * n + x) / 2 + ((t + x + y + z) % 2) * n * n * n * n;
}

static double validate_tile(void *op, int n, int t0, int first, const double *basis, Buffer &answer,
                            Buffer &source, const double *report) {
    int v = n * n * n, stride = 2 * n * v * 24;
    source.zero();
    std::array<double, 16> diff{};
#pragma omp parallel for num_threads(16)
    for (int j = 0; j < 16; ++j) {
        int col = first + j;
        auto column = basis + (size_t(t0) * 200 + col % 200) * v * 6;
        for (int i = 0; i < v; ++i)
            std::copy_n(column + i * 6, 6,
                        source.p + j * stride + 24 * site_of(n, t0, i) + col / 200 * 6);

        // Independent complex dot for one sink per column (800 checks, across all times).
        int t = (13 * col + 1) % (2 * n), row = (37 * col + 9) % 800;
        auto left = basis + (size_t(t) * 200 + row % 200) * v * 6;
        std::complex<double> val = 0;
        double scale = 0;
        for (int i = 0; i < v; ++i) {
            auto right = answer.p + j * stride + 24 * site_of(n, t, i) + row / 200 * 6;
            for (int c = 0; c < 6; c += 2) {
                std::complex<double> a(left[6 * i + c], left[6 * i + c + 1]),
                    b(right[c], right[c + 1]);
                val += std::conj(a) * b;
                scale += std::abs(a) * std::abs(b);
            }
        }
        auto p = report + 2 * ((size_t(t) * 800 + col) * 800 + row);
        diff[j] = std::abs(val - std::complex<double>(p[0], p[1])) / std::max(scale, 1e-300);
    }
    std::ostringstream record;
    verify(op, stride, answer, source, false, record);
    check(std::all_of(diff.begin(), diff.end(), good), "CPU projection mismatch");
    return *std::max_element(diff.begin(), diff.end());
}
