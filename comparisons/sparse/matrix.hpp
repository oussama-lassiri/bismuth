// Shared by both rivals: the converted matrix, the right-hand side, the residual and the clock.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Matrix {
    ptrdiff_t n;
    std::vector<int> start, col;
    std::vector<double> val;
    explicit Matrix(const char *path) {
        FILE *f = fopen(path, "rb");
        uint64_t head[2];
        if (!f || fread(head, 8, 2, f) != 2) { perror(path); exit(1); }
        n = head[0]; start.resize(n + 1); col.resize(head[1]); val.resize(head[1]);
        const size_t got = fread(start.data(), 4, n + 1, f) + fread(col.data(), 4, head[1], f) + fread(val.data(), 8, head[1], f);
        if (got != n + 1 + 2 * head[1]) { fprintf(stderr, "%s: too short\n", path); exit(1); }
        fclose(f);
    }
    bool symmetric() const {
        for (int i = 0; i < n; i++) for (int e = start[i]; e < start[i + 1]; e++) {
            const auto from = col.begin() + start[col[e]], to = col.begin() + start[col[e] + 1], at = std::lower_bound(from, to, i);
            if (at == to || *at != i || val[at - col.begin()] != val[e]) return false;
        }
        return true;
    }
    std::vector<double> rhs() const {
        std::vector<double> b(n);
        for (uint64_t i = 0; i < (uint64_t)n; i++) b[i] = double(i * 2654435761ull % 1000003) / 500001.5 - 1.0;
        return b;
    }
    double residual(const std::vector<double> &b, const std::vector<double> &x) const {
        double r2 = 0, b2 = 0;
        for (ptrdiff_t i = 0; i < n; i++) {
            double r = b[i];
            for (int e = start[i]; e < start[i + 1]; e++) r -= val[e] * x[col[e]];
            r2 += r * r; b2 += b[i] * b[i];
        }
        return std::sqrt(r2 / b2);
    }
};
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
