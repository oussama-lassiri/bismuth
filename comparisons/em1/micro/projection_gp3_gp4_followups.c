#define _GNU_SOURCE
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PANELS = 50, MAX_K = 512, OUT = PANELS * 48 };
static uint64_t rng_state = UINT64_C(0xa12485f093bce6d7);
static volatile double sink_value;

static double next_value(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(int64_t)rng_state * 0x1p-63;
}

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW,&ts)) abort();
    return (double)ts.tv_sec + 1e-9*(double)ts.tv_nsec;
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel16(size_t k, const double *a0, const double *a1,
                     const double *b, double *c0, double *c1, double beta) {
    __m512d x[6] = {0}, y[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0+8*p);
        __m512d v = _mm512_loadu_pd(a1+8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u,w,x[j]);
            y[j] = _mm512_fmadd_pd(v,w,y[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0+8*j, *v = c1+8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u,x[j]);
            _mm512_storeu_pd(v,y[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
        }
    }
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel24(size_t k, const double *a0, const double *a1,
                     const double *a2, const double *b, double *c0,
                     double *c1, double *c2, double beta) {
    __m512d x[6] = {0}, y[6] = {0}, z[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0+8*p);
        __m512d v = _mm512_loadu_pd(a1+8*p);
        __m512d q = _mm512_loadu_pd(a2+8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u,w,x[j]);
            y[j] = _mm512_fmadd_pd(v,w,y[j]);
            z[j] = _mm512_fmadd_pd(q,w,z[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0+8*j, *v = c1+8*j, *q = c2+8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u,x[j]);
            _mm512_storeu_pd(v,y[j]);
            _mm512_storeu_pd(q,z[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
            _mm512_storeu_pd(q,_mm512_add_pd(z[j],_mm512_loadu_pd(q)));
        }
    }
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel32(size_t k, const double *a0, const double *a1,
                     const double *a2, const double *a3, const double *b,
                     double *c0, double *c1, double *c2, double *c3,
                     double beta) {
    __m512d x[6] = {0}, y[6] = {0}, z[6] = {0}, q[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u0 = _mm512_loadu_pd(a0+8*p);
        __m512d u1 = _mm512_loadu_pd(a1+8*p);
        __m512d u2 = _mm512_loadu_pd(a2+8*p);
        __m512d u3 = _mm512_loadu_pd(a3+8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u0,w,x[j]);
            y[j] = _mm512_fmadd_pd(u1,w,y[j]);
            z[j] = _mm512_fmadd_pd(u2,w,z[j]);
            q[j] = _mm512_fmadd_pd(u3,w,q[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u0 = c0+8*j, *u1 = c1+8*j, *u2 = c2+8*j, *u3 = c3+8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u0,x[j]);
            _mm512_storeu_pd(u1,y[j]);
            _mm512_storeu_pd(u2,z[j]);
            _mm512_storeu_pd(u3,q[j]);
        } else {
            _mm512_storeu_pd(u0,_mm512_add_pd(x[j],_mm512_loadu_pd(u0)));
            _mm512_storeu_pd(u1,_mm512_add_pd(y[j],_mm512_loadu_pd(u1)));
            _mm512_storeu_pd(u2,_mm512_add_pd(z[j],_mm512_loadu_pd(u2)));
            _mm512_storeu_pd(u3,_mm512_add_pd(q[j],_mm512_loadu_pd(u3)));
        }
    }
}

__attribute__((noinline, target("avx512f,fma")))
static void kernel32_named(size_t k, const double *a0, const double *a1,
                           const double *a2, const double *a3, const double *b,
                           double *c0, double *c1, double *c2, double *c3,
                           double beta) {
    __m512d x0={0},x1={0},x2={0},x3={0},x4={0},x5={0};
    __m512d y0={0},y1={0},y2={0},y3={0},y4={0},y5={0};
    __m512d z0={0},z1={0},z2={0},z3={0},z4={0},z5={0};
    __m512d q0={0},q1={0},q2={0},q3={0},q4={0},q5={0};
#define FMA4(J) do {                                                               \
        __m512d w = _mm512_set1_pd(b[6*p+(J)]);                                    \
        x##J = _mm512_fmadd_pd(u0,w,x##J);                                         \
        y##J = _mm512_fmadd_pd(u1,w,y##J);                                         \
        z##J = _mm512_fmadd_pd(u2,w,z##J);                                         \
        q##J = _mm512_fmadd_pd(u3,w,q##J);                                         \
    } while (0)
    for (size_t p = 0; p < k; ++p) {
        __m512d u0 = _mm512_loadu_pd(a0+8*p);
        __m512d u1 = _mm512_loadu_pd(a1+8*p);
        __m512d u2 = _mm512_loadu_pd(a2+8*p);
        __m512d u3 = _mm512_loadu_pd(a3+8*p);
        FMA4(0); FMA4(1); FMA4(2); FMA4(3); FMA4(4); FMA4(5);
    }
#undef FMA4
#define STORE4(J) do {                                                             \
        double *u0=c0+8*(J), *u1=c1+8*(J), *u2=c2+8*(J), *u3=c3+8*(J);            \
        if (beta == 0.0) {                                                         \
            _mm512_storeu_pd(u0,x##J); _mm512_storeu_pd(u1,y##J);                  \
            _mm512_storeu_pd(u2,z##J); _mm512_storeu_pd(u3,q##J);                  \
        } else {                                                                   \
            _mm512_storeu_pd(u0,_mm512_add_pd(x##J,_mm512_loadu_pd(u0)));          \
            _mm512_storeu_pd(u1,_mm512_add_pd(y##J,_mm512_loadu_pd(u1)));          \
            _mm512_storeu_pd(u2,_mm512_add_pd(z##J,_mm512_loadu_pd(u2)));          \
            _mm512_storeu_pd(u3,_mm512_add_pd(q##J,_mm512_loadu_pd(u3)));          \
        }                                                                          \
    } while (0)
    STORE4(0); STORE4(1); STORE4(2); STORE4(3); STORE4(4); STORE4(5);
#undef STORE4
}

static void schedule_gp2(size_t k, const double *a, const double *b,
                         double *c, double beta) {
    for (size_t p = 0; p < PANELS; p += 2)
        kernel16(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,b,
                 c+p*48,c+(p+1)*48,beta);
}

static void schedule_gp3(size_t k, const double *a, const double *b,
                         double *c, double beta) {
    size_t p = 0;
    for (; p+2 < PANELS; p += 3)
        kernel24(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,a+(p+2)*8*MAX_K,b,
                 c+p*48,c+(p+1)*48,c+(p+2)*48,beta);
    if (p+1 < PANELS)
        kernel16(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,b,
                 c+p*48,c+(p+1)*48,beta);
}

static void schedule_gp4(size_t k, const double *a, const double *b,
                         double *c, double beta) {
    size_t p = 0;
    for (; p+3 < PANELS; p += 4)
        kernel32(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,a+(p+2)*8*MAX_K,
                 a+(p+3)*8*MAX_K,b,c+p*48,c+(p+1)*48,c+(p+2)*48,
                 c+(p+3)*48,beta);
    if (p+1 < PANELS)
        kernel16(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,b,
                 c+p*48,c+(p+1)*48,beta);
}

static void schedule_gp4_named(size_t k, const double *a, const double *b,
                               double *c, double beta) {
    size_t p = 0;
    for (; p+3 < PANELS; p += 4)
        kernel32_named(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,a+(p+2)*8*MAX_K,
                       a+(p+3)*8*MAX_K,b,c+p*48,c+(p+1)*48,c+(p+2)*48,
                       c+(p+3)*48,beta);
    if (p+1 < PANELS)
        kernel16(k,a+p*8*MAX_K,a+(p+1)*8*MAX_K,b,
                 c+p*48,c+(p+1)*48,beta);
}

__attribute__((noinline, optimize("no-tree-vectorize")))
static void scalar_reference(size_t k, const double *a, const double *b,
                             double *c, double beta) {
    for (size_t panel = 0; panel < PANELS; ++panel) {
        double x[6][8] = {{0}};
        const double *ap = a+panel*8*MAX_K;
        for (size_t p = 0; p < k; ++p)
            for (size_t j = 0; j < 6; ++j)
                for (size_t i = 0; i < 8; ++i)
                    x[j][i] = fma(ap[8*p+i],b[6*p+j],x[j][i]);
        for (size_t j = 0; j < 6; ++j)
            for (size_t i = 0; i < 8; ++i) {
                double *v = c+panel*48+j*8+i;
                *v = beta == 0.0 ? x[j][i] : x[j][i]+*v;
            }
    }
}

static int bits_equal(const double *a, const double *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t x,y;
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

static int verify(const double *a, const double *b) {
    double x[OUT], y[OUT], z[OUT], q[OUT], r[OUT];
    for (size_t k = 1; k <= MAX_K; ++k) for (int beta = 0; beta <= 1; ++beta) {
        for (size_t i = 0; i < OUT; ++i) x[i]=y[i]=z[i]=q[i]=r[i]=next_value();
        schedule_gp2(k,a,b,x,(double)beta);
        schedule_gp3(k,a,b,y,(double)beta);
        schedule_gp4(k,a,b,z,(double)beta);
        schedule_gp4_named(k,a,b,q,(double)beta);
        scalar_reference(k,a,b,r,(double)beta);
        if (!bits_equal(x,y,OUT) || !bits_equal(x,z,OUT) || !bits_equal(x,q,OUT) ||
            !bits_equal(x,r,OUT)) return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr,"usage: %s gp2|gp3|gp4|gp4n k beta iterations\n",argv[0]);
        return 2;
    }
    size_t k = strtoull(argv[2],0,10);
    int beta = atoi(argv[3]);
    size_t iterations = strtoull(argv[4],0,10);
    if (k == 0 || k > MAX_K || (beta != 0 && beta != 1) || iterations == 0)
        return 3;
    int mode = !strcmp(argv[1],"gp2") ? 2 : !strcmp(argv[1],"gp3") ? 3 :
               !strcmp(argv[1],"gp4") ? 4 : !strcmp(argv[1],"gp4n") ? 5 : 0;
    if (!mode) return 3;

    double *a = aligned_alloc(64,PANELS*8*MAX_K*sizeof(double));
    double *b = aligned_alloc(64,6*MAX_K*sizeof(double));
    double *c = aligned_alloc(64,OUT*sizeof(double));
    if (!a || !b || !c) return 4;
    for (size_t i = 0; i < PANELS*8*MAX_K; ++i) a[i]=next_value();
    for (size_t i = 0; i < 6*MAX_K; ++i) b[i]=next_value();
    for (size_t i = 0; i < OUT; ++i) c[i]=next_value();
    int checked = getenv("PROJECTION_SKIP_VERIFY") == NULL;
    if (checked && !verify(a,b)) return 5;

    double t0=now_seconds();
    for (size_t q=0;q<iterations;++q) {
        if (mode == 5) schedule_gp4_named(k,a,b,c,(double)beta);
        else if (mode == 4) schedule_gp4(k,a,b,c,(double)beta);
        else if (mode == 3) schedule_gp3(k,a,b,c,(double)beta);
        else schedule_gp2(k,a,b,c,(double)beta);
    }
    double t1=now_seconds(), checksum=0.0;
    for (size_t i=0;i<OUT;++i) checksum += c[i];
    sink_value += checksum;
    printf("mode=%s panels=%d k=%zu beta=%d iterations=%zu ns_per_bank_plane=%.6f "
           "checksum=%.17g verify=%s\n", argv[1],PANELS,k,beta,iterations,
           (t1-t0)*1e9/iterations,checksum,
           checked ? "scalar_fma_bitwise" : "skipped_timing_only");
    free(a); free(b); free(c);
    return 0;
}
