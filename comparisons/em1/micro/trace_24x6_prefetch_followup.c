#define _GNU_SOURCE
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_K = 512, TILE = 240, PLANE = 48 };
static volatile double sink_value;
static uint64_t rng_state = UINT64_C(0xb716ad63e10c2f59);

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) abort();
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double next_value(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(int64_t)rng_state * 0x1p-63;
}

#define KERNEL(NAME, DISTANCE)                                                     \
__attribute__((noinline, target("avx512f,fma")))                                  \
static void NAME(size_t k, const double *a0, const double *a1, const double *a2,   \
                 const double *b, double *c0, double *c1, double *c2, double beta) {\
    __m512d x[6] = {0}, y[6] = {0}, z[6] = {0};                                   \
    for (size_t p = 0; p < k; ++p) {                                               \
        if ((DISTANCE) && p + (DISTANCE) < k) {                                    \
            __builtin_prefetch(a0 + 8*(p + (DISTANCE)), 0, 3);                     \
            __builtin_prefetch(a1 + 8*(p + (DISTANCE)), 0, 3);                     \
            __builtin_prefetch(a2 + 8*(p + (DISTANCE)), 0, 3);                     \
            __builtin_prefetch(b  + 6*(p + (DISTANCE)), 0, 3);                     \
        }                                                                          \
        __m512d u = _mm512_loadu_pd(a0 + 8*p);                                     \
        __m512d v = _mm512_loadu_pd(a1 + 8*p);                                     \
        __m512d q = _mm512_loadu_pd(a2 + 8*p);                                     \
        for (size_t j = 0; j < 6; ++j) {                                           \
            __m512d w = _mm512_set1_pd(b[6*p+j]);                                  \
            x[j] = _mm512_fmadd_pd(u,w,x[j]);                                      \
            y[j] = _mm512_fmadd_pd(v,w,y[j]);                                      \
            z[j] = _mm512_fmadd_pd(q,w,z[j]);                                      \
        }                                                                          \
    }                                                                              \
    for (size_t j = 0; j < 6; ++j) {                                               \
        double *u = c0 + 8*j, *v = c1 + 8*j, *q = c2 + 8*j;                        \
        if (beta == 0.0) {                                                         \
            _mm512_storeu_pd(u,x[j]);                                              \
            _mm512_storeu_pd(v,y[j]);                                              \
            _mm512_storeu_pd(q,z[j]);                                              \
        } else {                                                                   \
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));            \
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));            \
            _mm512_storeu_pd(q,_mm512_add_pd(z[j],_mm512_loadu_pd(q)));            \
        }                                                                          \
    }                                                                              \
}

KERNEL(kernel_base, 0)
KERNEL(kernel_pf2, 2)
KERNEL(kernel_pf4, 4)
KERNEL(kernel_pf8, 8)
#undef KERNEL

__attribute__((noinline, target("avx512f,fma")))
static void kernel8(size_t k, const double *a, const double *b,
                    double *c, double beta) {
    __m512d x[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a+8*p);
        _mm_prefetch((const char *)(a+8*p+64),_MM_HINT_T0);
        for (size_t j = 0; j < 6; ++j)
            x[j] = _mm512_fmadd_pd(u,_mm512_set1_pd(b[6*p+j]),x[j]);
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c+8*j;
        if (beta == 0.0) _mm512_storeu_pd(u,x[j]);
        else _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
    }
}

typedef void (*kernel_fn)(size_t, const double *, const double *, const double *,
                          const double *, double *, double *, double *, double);

static void current3(size_t k, const double *a0, const double *a1,
                     const double *a2, const double *b, double *c0,
                     double *c1, double *c2, double beta) {
    kernel8(k,a0,b,c0,beta);
    kernel8(k,a1,b,c1,beta);
    kernel8(k,a2,b,c2,beta);
}

__attribute__((noinline, optimize("no-tree-vectorize")))
static void scalar_reference(size_t k, const double *a0, const double *a1,
                             const double *a2, const double *b, double *c0,
                             double *c1, double *c2, double beta) {
    double x[3][6][8] = {{{0}}};
    const double *a[3] = {a0,a1,a2};
    double *c[3] = {c0,c1,c2};
    for (size_t p = 0; p < k; ++p)
        for (size_t j = 0; j < 6; ++j)
            for (size_t q = 0; q < 3; ++q)
                for (size_t i = 0; i < 8; ++i)
                    x[q][j][i] = fma(a[q][8*p+i],b[6*p+j],x[q][j][i]);
    for (size_t q = 0; q < 3; ++q)
        for (size_t j = 0; j < 6; ++j)
            for (size_t i = 0; i < 8; ++i)
                c[q][8*j+i] = beta == 0.0 ? x[q][j][i]
                                           : x[q][j][i] + c[q][8*j+i];
}

static int bits_equal(const double *a, const double *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t x, y;
        memcpy(&x,a+i,8);
        memcpy(&y,b+i,8);
        if (x != y) {
            fprintf(stderr,"bit mismatch index=%zu lhs=%016" PRIx64
                           " rhs=%016" PRIx64 "\n",i,x,y);
            return 0;
        }
    }
    return 1;
}

static int verify_all(const double *a, const double *b) {
    kernel_fn candidates[] = {current3,kernel_base,kernel_pf2,kernel_pf4,kernel_pf8};
    double got[3*TILE], want[3*TILE];
    for (size_t k = 1; k <= MAX_K; ++k) {
        for (int beta = 0; beta <= 1; ++beta) {
            for (size_t f = 0; f < sizeof candidates/sizeof *candidates; ++f) {
                for (size_t i = 0; i < 3*TILE; ++i)
                    got[i] = want[i] = next_value();
                candidates[f](k,a,a+8*MAX_K,a+16*MAX_K,b,
                              got+PLANE,got+TILE+PLANE,got+2*TILE+PLANE,
                              (double)beta);
                scalar_reference(k,a,a+8*MAX_K,a+16*MAX_K,b,
                                 want+PLANE,want+TILE+PLANE,want+2*TILE+PLANE,
                                 (double)beta);
                if (!bits_equal(got,want,3*TILE)) return 0;
            }
        }
    }
    return 1;
}

static kernel_fn select_kernel(const char *name) {
    if (!strcmp(name,"base")) return kernel_base;
    if (!strcmp(name,"current3")) return current3;
    if (!strcmp(name,"pf2")) return kernel_pf2;
    if (!strcmp(name,"pf4")) return kernel_pf4;
    if (!strcmp(name,"pf8")) return kernel_pf8;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr,"usage: %s current3|base|pf2|pf4|pf8 k beta banks iterations\n",argv[0]);
        return 2;
    }
    kernel_fn fn = select_kernel(argv[1]);
    size_t k = strtoull(argv[2],0,10);
    int beta = atoi(argv[3]);
    size_t banks = strtoull(argv[4],0,10);
    size_t iterations = strtoull(argv[5],0,10);
    if (!fn || !k || k > MAX_K || (beta != 0 && beta != 1) || !banks || !iterations)
        return 3;

    const size_t a_stride = 24*MAX_K, b_stride = 6*MAX_K, c_stride = 3*TILE;
    double *a = aligned_alloc(64,banks*a_stride*sizeof(double));
    double *b = aligned_alloc(64,banks*b_stride*sizeof(double));
    double *c = aligned_alloc(64,banks*c_stride*sizeof(double));
    if (!a || !b || !c) return 4;
    for (size_t i = 0; i < banks*a_stride; ++i) a[i] = next_value();
    for (size_t i = 0; i < banks*b_stride; ++i) b[i] = next_value();
    for (size_t i = 0; i < banks*c_stride; ++i) c[i] = next_value();
    int checked = getenv("TRACE_SKIP_VERIFY") == NULL;
    if (checked && !verify_all(a,b)) return 5;

    double t0 = now_seconds();
    for (size_t q = 0; q < iterations; ++q) {
        size_t bank = q % banks;
        double *aa = a + bank*a_stride;
        double *bb = b + bank*b_stride;
        double *cc = c + bank*c_stride;
        fn(k,aa,aa+8*MAX_K,aa+16*MAX_K,bb,
           cc+PLANE,cc+TILE+PLANE,cc+2*TILE+PLANE,(double)beta);
    }
    double t1 = now_seconds(), checksum = 0.0;
    for (size_t i = 0; i < banks*c_stride; ++i) checksum += c[i];
    sink_value += checksum;
    printf("mode=%s k=%zu beta=%d banks=%zu iterations=%zu ns_per_call=%.6f "
           "checksum=%.17g verify=%s\n",
           argv[1],k,beta,banks,iterations,(t1-t0)*1e9/iterations,checksum,
           checked ? "scalar_fma_bitwise" : "skipped");
    free(a); free(b); free(c);
    return 0;
}
