#define _GNU_SOURCE
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile double sink_value;

static inline double seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) abort();
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint64_t state = UINT64_C(0x8f4d76c2a193b5e7);
static double value(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (double)(int64_t)state * 0x1p-63;
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel8(size_t k, const double *a, const double *b,
                    double *c, size_t ldc, double beta) {
    __m512d acc[6] = {
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd(),
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()
    };
    const double *ap = a;
    const double *bp = b;
    for (size_t p = 0; p < k; ++p) {
        __m512d va = _mm512_loadu_pd(ap);
        _mm_prefetch((const char *)(ap + 64), _MM_HINT_T0);
        for (size_t j = 0; j < 6; ++j) {
            acc[j] = _mm512_fmadd_pd(va, _mm512_set1_pd(bp[j]), acc[j]);
        }
        ap += 8;
        bp += 6;
    }
    for (size_t j = 0; j < 6; ++j) {
        double *cp = c + j * ldc;
        if (beta == 0.0) {
            _mm512_storeu_pd(cp, acc[j]);
        } else {
            _mm512_storeu_pd(cp, _mm512_add_pd(acc[j], _mm512_loadu_pd(cp)));
        }
    }
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel16(size_t k, const double *a0, const double *a1,
                     const double *b, double *c0, double *c1,
                     size_t ldc, double beta) {
    __m512d x[6] = {
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd(),
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()
    };
    __m512d y[6] = {
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd(),
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()
    };
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8 * p);
        __m512d v = _mm512_loadu_pd(a1 + 8 * p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6 * p + j]);
            x[j] = _mm512_fmadd_pd(u, w, x[j]);
            y[j] = _mm512_fmadd_pd(v, w, y[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + j * ldc;
        double *v = c1 + j * ldc;
        if (beta == 0.0) {
            _mm512_storeu_pd(u, x[j]);
            _mm512_storeu_pd(v, y[j]);
        } else {
            _mm512_storeu_pd(u, _mm512_add_pd(x[j], _mm512_loadu_pd(u)));
            _mm512_storeu_pd(v, _mm512_add_pd(y[j], _mm512_loadu_pd(v)));
        }
    }
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel24(size_t k, const double *a0, const double *a1,
                     const double *a2, const double *b, double *c0,
                     double *c1, double *c2, size_t ldc, double beta) {
    __m512d x[6] = {
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd(),
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()
    };
    __m512d y[6] = {
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd(),
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()
    };
    __m512d z[6] = {
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd(),
        _mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()
    };
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8 * p);
        __m512d v = _mm512_loadu_pd(a1 + 8 * p);
        __m512d q = _mm512_loadu_pd(a2 + 8 * p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6 * p + j]);
            x[j] = _mm512_fmadd_pd(u, w, x[j]);
            y[j] = _mm512_fmadd_pd(v, w, y[j]);
            z[j] = _mm512_fmadd_pd(q, w, z[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + j * ldc;
        double *v = c1 + j * ldc;
        double *q = c2 + j * ldc;
        if (beta == 0.0) {
            _mm512_storeu_pd(u, x[j]);
            _mm512_storeu_pd(v, y[j]);
            _mm512_storeu_pd(q, z[j]);
        } else {
            _mm512_storeu_pd(u, _mm512_add_pd(x[j], _mm512_loadu_pd(u)));
            _mm512_storeu_pd(v, _mm512_add_pd(y[j], _mm512_loadu_pd(v)));
            _mm512_storeu_pd(q, _mm512_add_pd(z[j], _mm512_loadu_pd(q)));
        }
    }
}

static int same_bits(const double *a, const double *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t x, y;
        memcpy(&x, a + i, sizeof(x));
        memcpy(&y, b + i, sizeof(y));
        if (x != y) return 0;
    }
    return 1;
}

static void old_pair(size_t k, const double *a0, const double *a1,
                     const double *b, double *c, double beta, size_t iters) {
    for (size_t q = 0; q < iters; ++q) {
        kernel8(k, a0, b, c, 8, beta);
        kernel8(k, a1, b, c + 48, 8, beta);
    }
}

static void fused_pair(size_t k, const double *a0, const double *a1,
                       const double *b, double *c, double beta, size_t iters) {
    for (size_t q = 0; q < iters; ++q) {
        kernel16(k, a0, a1, b, c, c + 48, 8, beta);
    }
}

static double measure(int fused, size_t k, const double *a0, const double *a1,
                      const double *b, double *c, double beta, size_t iters) {
    double t0 = seconds();
    if (fused) fused_pair(k, a0, a1, b, c, beta, iters);
    else old_pair(k, a0, a1, b, c, beta, iters);
    double t1 = seconds();
    double sum = 0.0;
    for (size_t i = 0; i < 96; ++i) sum += c[i];
    sink_value += sum;
    return (t1 - t0) * 1e9 / (double)iters;
}

static void current_three(size_t k, const double *a0, const double *a1,
                          const double *a2, const double *b, double *c,
                          double beta, size_t iters) {
    for (size_t q = 0; q < iters; ++q) {
        kernel16(k, a0, a1, b, c, c + 48, 8, beta);
        kernel8(k, a2, b, c + 96, 8, beta);
    }
}

static void triple(size_t k, const double *a0, const double *a1,
                   const double *a2, const double *b, double *c,
                   double beta, size_t iters) {
    for (size_t q = 0; q < iters; ++q) {
        kernel24(k, a0, a1, a2, b, c, c + 48, c + 96, 8, beta);
    }
}

static double measure_three(int use_triple, size_t k, const double *a0,
                            const double *a1, const double *a2,
                            const double *b, double *c, double beta,
                            size_t iters) {
    double t0 = seconds();
    if (use_triple) triple(k, a0, a1, a2, b, c, beta, iters);
    else current_three(k, a0, a1, a2, b, c, beta, iters);
    double t1 = seconds();
    double sum = 0.0;
    for (size_t i = 0; i < 144; ++i) sum += c[i];
    sink_value += sum;
    return (t1 - t0) * 1e9 / (double)iters;
}

enum { BANK_JP = 4, BANK_PLANES = 3, BANK_SP = 3, BANK_OUT = BANK_JP * BANK_PLANES * 144 };
enum { BANK5_SP = 5, BANK5_TILE = 240, BANK5_OUT = BANK_JP * BANK_PLANES * BANK5_TILE };

static void bank21(int use_triple, size_t k, const double *a,
                   const double *b, double *c, double beta, size_t iters) {
    for (size_t q = 0; q < iters; ++q) {
        for (size_t jp = 0; jp < BANK_JP; ++jp) {
            for (size_t plane = 0; plane < BANK_PLANES; ++plane) {
                const double *a0 = a + (0 * BANK_PLANES + plane) * 8 * k;
                const double *a1 = a + (1 * BANK_PLANES + plane) * 8 * k;
                const double *a2 = a + (2 * BANK_PLANES + plane) * 8 * k;
                const double *bp = b + (jp * BANK_PLANES + plane) * 6 * k;
                double *cp = c + (jp * BANK_PLANES + plane) * 144;
                if (use_triple) triple(k, a0, a1, a2, bp, cp, beta, 1);
                else current_three(k, a0, a1, a2, bp, cp, beta, 1);
            }
        }
    }
}

static double measure_bank21(int use_triple, size_t k, const double *a,
                             const double *b, double *c, double beta,
                             size_t iters) {
    double t0 = seconds();
    bank21(use_triple, k, a, b, c, beta, iters);
    double t1 = seconds();
    double sum = 0.0;
    for (size_t i = 0; i < BANK_OUT; ++i) sum += c[i];
    sink_value += sum;
    return (t1 - t0) * 1e9 / (double)iters;
}

static void bank5(int use_triple, size_t k, const double *a,
                  const double *b, double *c, double beta, size_t iters) {
    for (size_t q = 0; q < iters; ++q) {
        for (size_t jp = 0; jp < BANK_JP; ++jp) {
            for (size_t plane = 0; plane < BANK_PLANES; ++plane) {
                const double *ap[5];
                for (size_t ip = 0; ip < 5; ++ip) ap[ip] = a + (ip * BANK_PLANES + plane) * 8 * k;
                const double *bp = b + (jp * BANK_PLANES + plane) * 6 * k;
                double *cp = c + (jp * BANK_PLANES + plane) * BANK5_TILE;
                kernel16(k, ap[0], ap[1], bp, cp, cp + 48, 8, beta);
                if (use_triple) kernel24(k, ap[2], ap[3], ap[4], bp, cp + 96, cp + 144, cp + 192, 8, beta);
                else {
                    kernel16(k, ap[2], ap[3], bp, cp + 96, cp + 144, 8, beta);
                    kernel8(k, ap[4], bp, cp + 192, 8, beta);
                }
            }
        }
    }
}

static double measure_bank5(int use_triple, size_t k, const double *a,
                            const double *b, double *c, double beta,
                            size_t iters) {
    double t0 = seconds();
    bank5(use_triple, k, a, b, c, beta, iters);
    double t1 = seconds();
    double sum = 0.0;
    for (size_t i = 0; i < BANK5_OUT; ++i) sum += c[i];
    sink_value += sum;
    return (t1 - t0) * 1e9 / (double)iters;
}

int main(void) {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("fma")) {
        fprintf(stderr, "AVX-512F/FMA required\n");
        return 2;
    }
    for (size_t kidx = 0; kidx < 4; ++kidx) {
        const size_t ks[4] = {1, 383, 384, 385};
        size_t k = ks[kidx];
        double *a0 = aligned_alloc(64, 8 * k * sizeof(double));
        double *a1 = aligned_alloc(64, 8 * k * sizeof(double));
        double *a2 = aligned_alloc(64, 8 * k * sizeof(double));
        double *b = aligned_alloc(64, 6 * k * sizeof(double));
        if (!a0 || !a1 || !a2 || !b) abort();
        for (size_t i = 0; i < 8 * k; ++i) { a0[i] = value(); a1[i] = value(); a2[i] = value(); }
        for (size_t i = 0; i < 6 * k; ++i) b[i] = value();
        for (int bi = 0; bi < 2; ++bi) {
            double beta = (double)bi;
            double old[96], fused[96];
            for (size_t i = 0; i < 96; ++i) old[i] = fused[i] = value();
            old_pair(k, a0, a1, b, old, beta, 1);
            fused_pair(k, a0, a1, b, fused, beta, 1);
            if (!same_bits(old, fused, 96)) {
                fprintf(stderr, "bit mismatch k=%zu beta=%.0f\n", k, beta);
                return 1;
            }
            printf("CORRECT k=%zu beta=%.0f\n", k, beta);
            double current[144], candidate[144];
            for (size_t i = 0; i < 144; ++i) current[i] = candidate[i] = value();
            current_three(k, a0, a1, a2, b, current, beta, 1);
            triple(k, a0, a1, a2, b, candidate, beta, 1);
            if (!same_bits(current, candidate, 144)) {
                fprintf(stderr, "triple bit mismatch k=%zu beta=%.0f\n", k, beta);
                return 1;
            }
            printf("TRIPLE_CORRECT k=%zu beta=%.0f\n", k, beta);
        }
        free(a0); free(a1); free(a2); free(b);
    }

    const size_t k = 384;
    const size_t iters = 20000;
    double *a0 = aligned_alloc(64, 8 * k * sizeof(double));
    double *a1 = aligned_alloc(64, 8 * k * sizeof(double));
    double *b = aligned_alloc(64, 6 * k * sizeof(double));
    if (!a0 || !a1 || !b) abort();
    for (size_t i = 0; i < 8 * k; ++i) { a0[i] = value(); a1[i] = value(); }
    for (size_t i = 0; i < 6 * k; ++i) b[i] = value();
    double c0[96], c1[96];
    for (int bi = 0; bi < 2; ++bi) {
        double beta = (double)bi;
        for (size_t i = 0; i < 96; ++i) c0[i] = c1[i] = value();
        old_pair(k, a0, a1, b, c0, beta, 64);
        fused_pair(k, a0, a1, b, c1, beta, 64);
        for (int trial = 0; trial < 12; ++trial) {
            int fused_first = trial & 1;
            double old_ns, fused_ns;
            if (fused_first) {
                fused_ns = measure(1, k, a0, a1, b, c1, beta, iters);
                old_ns = measure(0, k, a0, a1, b, c0, beta, iters);
            } else {
                old_ns = measure(0, k, a0, a1, b, c0, beta, iters);
                fused_ns = measure(1, k, a0, a1, b, c1, beta, iters);
            }
            printf("PAIR beta=%.0f trial=%d order=%s old_ns=%.3f fused_ns=%.3f delta_pct=%.6f\n",
                   beta, trial, fused_first ? "fused-first" : "old-first",
                   old_ns, fused_ns, 100.0 * (old_ns - fused_ns) / old_ns);
        }
    }
    double *a2 = aligned_alloc(64, 8 * k * sizeof(double));
    if (!a2) abort();
    for (size_t i = 0; i < 8 * k; ++i) a2[i] = value();
    for (int bi = 0; bi < 2; ++bi) {
        double beta = (double)bi;
        double current[144], candidate[144];
        for (size_t i = 0; i < 144; ++i) current[i] = candidate[i] = value();
        current_three(k, a0, a1, a2, b, current, beta, 1);
        triple(k, a0, a1, a2, b, candidate, beta, 1);
        if (!same_bits(current, candidate, 144)) {
            fprintf(stderr, "triple bit mismatch k=%zu beta=%.0f\n", k, beta);
            return 1;
        }
        printf("TRIPLE_CORRECT k=%zu beta=%.0f\n", k, beta);
        current_three(k, a0, a1, a2, b, current, beta, 64);
        triple(k, a0, a1, a2, b, candidate, beta, 64);
        for (int trial = 0; trial < 12; ++trial) {
            int triple_first = trial & 1;
            double current_ns, triple_ns;
            if (triple_first) {
                triple_ns = measure_three(1, k, a0, a1, a2, b, candidate, beta, iters);
                current_ns = measure_three(0, k, a0, a1, a2, b, current, beta, iters);
            } else {
                current_ns = measure_three(0, k, a0, a1, a2, b, current, beta, iters);
                triple_ns = measure_three(1, k, a0, a1, a2, b, candidate, beta, iters);
            }
            printf("TRIPLE_PAIR beta=%.0f trial=%d order=%s current_ns=%.3f triple_ns=%.3f delta_pct=%.6f\n",
                   beta, trial, triple_first ? "triple-first" : "current-first",
                   current_ns, triple_ns, 100.0 * (current_ns - triple_ns) / current_ns);
        }
    }
    double *bank_a = aligned_alloc(64, BANK_SP * BANK_PLANES * 8 * k * sizeof(double));
    double *bank_b = aligned_alloc(64, BANK_JP * BANK_PLANES * 6 * k * sizeof(double));
    double *bank_current_out = aligned_alloc(64, BANK_OUT * sizeof(double));
    double *bank_triple_out = aligned_alloc(64, BANK_OUT * sizeof(double));
    if (!bank_a || !bank_b || !bank_current_out || !bank_triple_out) abort();
    for (size_t i = 0; i < BANK_SP * BANK_PLANES * 8 * k; ++i) bank_a[i] = value();
    for (size_t i = 0; i < BANK_JP * BANK_PLANES * 6 * k; ++i) bank_b[i] = value();
    for (int bi = 0; bi < 2; ++bi) {
        double beta = (double)bi;
        for (size_t i = 0; i < BANK_OUT; ++i) bank_current_out[i] = bank_triple_out[i] = value();
        bank21(0, k, bank_a, bank_b, bank_current_out, beta, 1);
        bank21(1, k, bank_a, bank_b, bank_triple_out, beta, 1);
        if (!same_bits(bank_current_out, bank_triple_out, BANK_OUT)) {
            fprintf(stderr, "bank21 bit mismatch beta=%.0f\n", beta);
            return 1;
        }
        printf("BANK21_CORRECT beta=%.0f outputs=%d\n", beta, BANK_OUT);
        bank21(0, k, bank_a, bank_b, bank_current_out, beta, 16);
        bank21(1, k, bank_a, bank_b, bank_triple_out, beta, 16);
        for (int trial = 0; trial < 12; ++trial) {
            int triple_first = trial & 1;
            double current_ns, triple_ns;
            if (triple_first) {
                triple_ns = measure_bank21(1, k, bank_a, bank_b, bank_triple_out, beta, 2000);
                current_ns = measure_bank21(0, k, bank_a, bank_b, bank_current_out, beta, 2000);
            } else {
                current_ns = measure_bank21(0, k, bank_a, bank_b, bank_current_out, beta, 2000);
                triple_ns = measure_bank21(1, k, bank_a, bank_b, bank_triple_out, beta, 2000);
            }
            printf("BANK21_PAIR beta=%.0f trial=%d order=%s current_ns=%.3f triple_ns=%.3f delta_pct=%.6f\n",
                   beta, trial, triple_first ? "triple-first" : "current-first",
                   current_ns, triple_ns, 100.0 * (current_ns - triple_ns) / current_ns);
        }
    }
    double *bank5_a = aligned_alloc(64, BANK5_SP * BANK_PLANES * 8 * k * sizeof(double));
    double *bank5_current_out = aligned_alloc(64, BANK5_OUT * sizeof(double));
    double *bank5_triple_out = aligned_alloc(64, BANK5_OUT * sizeof(double));
    if (!bank5_a || !bank5_current_out || !bank5_triple_out) abort();
    for (size_t i = 0; i < BANK5_SP * BANK_PLANES * 8 * k; ++i) bank5_a[i] = value();
    for (int bi = 0; bi < 2; ++bi) {
        double beta = (double)bi;
        for (size_t i = 0; i < BANK5_OUT; ++i) bank5_current_out[i] = bank5_triple_out[i] = value();
        bank5(0, k, bank5_a, bank_b, bank5_current_out, beta, 1);
        bank5(1, k, bank5_a, bank_b, bank5_triple_out, beta, 1);
        if (!same_bits(bank5_current_out, bank5_triple_out, BANK5_OUT)) {
            fprintf(stderr, "bank5 bit mismatch beta=%.0f\n", beta);
            return 1;
        }
        printf("BANK5_CORRECT beta=%.0f outputs=%d\n", beta, BANK5_OUT);
        bank5(0, k, bank5_a, bank_b, bank5_current_out, beta, 16);
        bank5(1, k, bank5_a, bank_b, bank5_triple_out, beta, 16);
        for (int trial = 0; trial < 12; ++trial) {
            int triple_first = trial & 1;
            double current_ns, triple_ns;
            if (triple_first) {
                triple_ns = measure_bank5(1, k, bank5_a, bank_b, bank5_triple_out, beta, 1600);
                current_ns = measure_bank5(0, k, bank5_a, bank_b, bank5_current_out, beta, 1600);
            } else {
                current_ns = measure_bank5(0, k, bank5_a, bank_b, bank5_current_out, beta, 1600);
                triple_ns = measure_bank5(1, k, bank5_a, bank_b, bank5_triple_out, beta, 1600);
            }
            printf("BANK5_PAIR beta=%.0f trial=%d order=%s current_ns=%.3f triple_ns=%.3f delta_pct=%.6f\n",
                   beta, trial, triple_first ? "triple-first" : "current-first",
                   current_ns, triple_ns, 100.0 * (current_ns - triple_ns) / current_ns);
        }
    }
    printf("SINK %.17g\n", sink_value);
    free(a0); free(a1); free(a2); free(b);
    free(bank_a); free(bank_b); free(bank_current_out); free(bank_triple_out);
    free(bank5_a); free(bank5_current_out); free(bank5_triple_out);
    return 0;
}
