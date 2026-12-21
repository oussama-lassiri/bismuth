#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using Clock = std::chrono::steady_clock;
using std::string;
constexpr int lanes = 16;
constexpr double target = 1e-10;
extern "C" {
unsigned char *SHA256(const unsigned char *, size_t, unsigned char *);
void *cpu_new(const char *, size_t, double);
void cpu_apply(void *, const double *, double *);
void cpu_source(void *, double *, size_t, const uint64_t *);
double cpu_check(void *, const double *, const double *);
void cpu_free(void *);
}

static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static void check(bool ok, const string &what) {
    if (!ok)
        throw std::runtime_error(what);
}
static void cuda_ok(cudaError_t result) {
    check(result == cudaSuccess, cudaGetErrorString(result));
}
static bool good(double r) { return std::isfinite(r) && r >= 0 && r <= target; }
static double cpu_limit = target; // for the independent check of solved columns only
using Digest = std::array<unsigned char, 32>;
static Digest sha(const void *p, size_t bytes) {
    Digest d;
    check(SHA256(static_cast<const unsigned char *>(p), bytes, d.data()), "SHA256");
    return d;
}
static string hex_digest(const Digest &d) {
    std::ostringstream s;
    for (auto v : d)
        s << std::hex << std::setw(2) << std::setfill('0') << int(v);
    return s.str();
}
using Hashes = std::array<Digest, lanes>;
static Hashes fingerprints(const double *p, size_t stride) {
    Hashes h;
#pragma omp parallel for num_threads(16) schedule(static)
    for (int j = 0; j < lanes; j++)
        h[j] = sha(p + j * stride, stride * sizeof(double));
    return h;
}
static string batch_hash(const Hashes &h) { return hex_digest(sha(h.data(), sizeof h)); }
template <class Container> static string numbers(const Container &v) {
    std::ostringstream s;
    s << std::setprecision(17) << '[';
    bool first = true;
    for (auto x : v) {
        if (!first)
            s << ',';
        s << x;
        first = false;
    }
    return s.str() + ']';
}

struct Buffer {
    double *p = nullptr;
    bool locked;
    size_t count;
    Buffer(size_t size, bool pin) : locked(pin), count(size) {
        if (pin)
            cuda_ok(cudaHostAlloc(&p, count * sizeof(double), cudaHostAllocDefault));
        else
            p = new double[count];
        cudaPointerAttributes a{};
        cuda_ok(cudaPointerGetAttributes(&a, p));
        check(a.type == (pin ? cudaMemoryTypeHost : cudaMemoryTypeUnregistered),
              "unexpected host memory");
        zero();
    }
    void zero() {
#pragma omp parallel for num_threads(16) schedule(static)
        for (size_t i = 0; i < count; i++)
            p[i] = 0.;
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() {
        if (locked)
            cudaFreeHost(p);
        else
            delete[] p;
    }
};

static void source(void *op, Buffer &b, const string &id, int t) {
    uint64_t seeds[4];
    for (int j = 0; j < 4; j++) {
        string key = "BI266:" + id + ":" + std::to_string(j);
        auto h = sha(key.data(), key.size());
        std::memcpy(seeds + j, h.data(), 8); // little-endian x86-64
    }
    b.zero();
    cpu_source(op, b.p, t, seeds);
}

static double relative(const double *x, const double *ref, size_t n) {
    double dif = 0, norm = 0;
    for (size_t i = 0; i < n; i++) {
        dif += (x[i] - ref[i]) * (x[i] - ref[i]);
        norm += ref[i] * ref[i];
    }
    return std::sqrt(dif / norm);
}

struct Results {
    double pack = 0, api = 0, unpack = 0, delivery = 0;
    string details;
};

static void verify(void *op, size_t stride, const Buffer &x, const Buffer &b, bool smoke,
                   std::ostringstream &record) {
    auto t = Clock::now();
    std::array<double, lanes> res;
    cpu_set_t mask;
    check(!sched_getaffinity(0, sizeof mask, &mask) && CPU_COUNT(&mask) >= lanes,
          "verification mask narrower than 16 CPUs");
    int workers = 0;
#pragma omp parallel num_threads(16)
    {
#pragma omp single
        workers = omp_get_num_threads();
#pragma omp for schedule(static, 1)
        for (int j = 0; j < lanes; j++)
            res[j] = cpu_check(op, x.p + j * stride, b.p + j * stride);
    }
    double ms = elapsed(t);
    std::cout << "VERIFY workers=" << workers << " ms=" << ms << " errors=" << numbers(res)
              << std::endl;
    auto within = [](double r) { return std::isfinite(r) && r >= 0 && r <= cpu_limit; };
    check(workers == lanes && std::all_of(res.begin(), res.end(), within), "full CPU check failed");
    if (smoke) {
        check(!good(cpu_check(op, x.p + stride, b.p)), "permuted lane accepted");
        double saved = x.p[0];
        x.p[0] = NAN;
        check(!good(cpu_check(op, x.p, b.p)), "NaN accepted");
        x.p[0] = saved;
    }
    record << ",\"workers\":" << workers << ",\"verify_ms\":" << ms << ",\"cpu\":" << numbers(res);
}
