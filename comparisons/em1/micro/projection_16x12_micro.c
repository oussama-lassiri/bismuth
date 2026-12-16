#define _GNU_SOURCE
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_K = 512, MAX_PAIRS = 67, A_STRIDE = 16 * MAX_K,
       BPAIR_STRIDE = 12 * MAX_K, CPAIR_STRIDE = 192 };
static uint64_t rng_state = UINT64_C(0x71da049b2c8e5f63);
static volatile double sink_value;

static double value(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(int64_t)rng_state * 0x1p-63;
}

static double seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) abort();
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Exact C translation of PR #12's retained two-panel projection kernel. */
__attribute__((noinline, target("avx512f,fma")))
static void kernel16x6(size_t k, const double *a0, const double *a1,
                       const double *b, double *c0, double *c1, double beta) {
    __m512d x[6] = {0}, y[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8*p);
        __m512d v = _mm512_loadu_pd(a1 + 8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u,w,x[j]);
            y[j] = _mm512_fmadd_pd(v,w,y[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + 8*j, *v = c1 + 8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
        }
    }
}

/* Two A panels by two adjacent six-column B panels. Named accumulators keep
   the 24 live sums in registers while preserving each output's K order. */
__attribute__((noinline, target("avx512f,fma")))
static void kernel16x12(size_t k, const double *a0, const double *a1,
                        const double *b0, const double *b1,
                        double *c00, double *c10, double *c01, double *c11,
                        double beta) {
    __m512d x0={0},x1={0},x2={0},x3={0},x4={0},x5={0};
    __m512d x6={0},x7={0},x8={0},x9={0},x10={0},x11={0};
    __m512d y0={0},y1={0},y2={0},y3={0},y4={0},y5={0};
    __m512d y6={0},y7={0},y8={0},y9={0},y10={0},y11={0};
#define FMA2(J, BP) do {                                                           \
        __m512d w = _mm512_set1_pd((BP)[6*p+((J)%6)]);                            \
        x##J = _mm512_fmadd_pd(u,w,x##J);                                         \
        y##J = _mm512_fmadd_pd(v,w,y##J);                                         \
    } while (0)
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8*p);
        __m512d v = _mm512_loadu_pd(a1 + 8*p);
        FMA2(0,b0); FMA2(1,b0); FMA2(2,b0); FMA2(3,b0); FMA2(4,b0); FMA2(5,b0);
        FMA2(6,b1); FMA2(7,b1); FMA2(8,b1); FMA2(9,b1); FMA2(10,b1); FMA2(11,b1);
    }
#undef FMA2
#define STORE2(J, C0, C1) do {                                                     \
        double *u=(C0)+8*((J)%6), *v=(C1)+8*((J)%6);                              \
        if (beta == 0.0) {                                                        \
            _mm512_storeu_pd(u,x##J); _mm512_storeu_pd(v,y##J);                  \
        } else {                                                                  \
            _mm512_storeu_pd(u,_mm512_add_pd(x##J,_mm512_loadu_pd(u)));          \
            _mm512_storeu_pd(v,_mm512_add_pd(y##J,_mm512_loadu_pd(v)));          \
        }                                                                         \
    } while (0)
    STORE2(0,c00,c10); STORE2(1,c00,c10); STORE2(2,c00,c10);
    STORE2(3,c00,c10); STORE2(4,c00,c10); STORE2(5,c00,c10);
    STORE2(6,c01,c11); STORE2(7,c01,c11); STORE2(8,c01,c11);
    STORE2(9,c01,c11); STORE2(10,c01,c11); STORE2(11,c01,c11);
#undef STORE2
}

static void baseline(size_t k, size_t pairs, const double *a, const double *b,
                     double *c, double beta) {
    for (size_t q = 0; q < pairs; ++q) {
        const double *bp = b + q*BPAIR_STRIDE;
        double *cp = c + q*CPAIR_STRIDE;
        kernel16x6(k,a,a+8*MAX_K,bp,cp,cp+48,beta);
        kernel16x6(k,a,a+8*MAX_K,bp+6*MAX_K,cp+96,cp+144,beta);
    }
}

static void candidate(size_t k, size_t pairs, const double *a, const double *b,
                      double *c, double beta) {
    for (size_t q = 0; q < pairs; ++q) {
        const double *bp = b + q*BPAIR_STRIDE;
        double *cp = c + q*CPAIR_STRIDE;
        kernel16x12(k,a,a+8*MAX_K,bp,bp+6*MAX_K,
                    cp,cp+48,cp+96,cp+144,beta);
    }
}

__attribute__((noinline, optimize("no-tree-vectorize")))
static void reference(size_t k, size_t pairs, const double *a, const double *b,
                      double *c, double beta) {
    for (size_t q = 0; q < pairs; ++q) {
        for (size_t panel = 0; panel < 2; ++panel) {
            for (size_t col = 0; col < 12; ++col) {
                double x[8] = {0};
                const double *ap = a + panel*8*MAX_K;
                const double *bp = b + q*BPAIR_STRIDE + (col/6)*6*MAX_K;
                for (size_t p = 0; p < k; ++p)
                    for (size_t i = 0; i < 8; ++i)
                        x[i] = fma(ap[8*p+i],bp[6*p+col%6],x[i]);
                double *cp = c + q*CPAIR_STRIDE + (col/6)*96 + panel*48 + (col%6)*8;
                for (size_t i = 0; i < 8; ++i)
                    cp[i] = beta == 0.0 ? x[i] : x[i] + cp[i];
            }
        }
    }
}

static int equal_bits(const double *x, const double *y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t a,b; memcpy(&a,x+i,8); memcpy(&b,y+i,8);
        if (a != b) {
            fprintf(stderr,"bit mismatch index=%zu lhs=%016" PRIx64 " rhs=%016" PRIx64 "\n",i,a,b);
            return 0;
        }
    }
    return 1;
}

static int verify(const double *a, const double *b) {
    double x[CPAIR_STRIDE], y[CPAIR_STRIDE], z[CPAIR_STRIDE];
    for (size_t k = 1; k <= MAX_K; ++k) for (int beta = 0; beta <= 1; ++beta) {
        for (size_t i = 0; i < CPAIR_STRIDE; ++i) x[i]=y[i]=z[i]=value();
        baseline(k,1,a,b,x,(double)beta);
        candidate(k,1,a,b,y,(double)beta);
        reference(k,1,a,b,z,(double)beta);
        if (!equal_bits(x,y,CPAIR_STRIDE) || !equal_bits(x,z,CPAIR_STRIDE)) return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr,"usage: %s baseline|candidate k beta pairs iterations\n",argv[0]);
        return 2;
    }
    size_t k=strtoull(argv[2],0,10), pairs=strtoull(argv[4],0,10), iters=strtoull(argv[5],0,10);
    int beta=atoi(argv[3]);
    if (!k || k>MAX_K || (beta!=0 && beta!=1) || !pairs || pairs>MAX_PAIRS || !iters) return 3;
    int mode=!strcmp(argv[1],"baseline") ? 1 : !strcmp(argv[1],"candidate") ? 2 : 0;
    if (!mode) return 3;
    double *a=aligned_alloc(64,A_STRIDE*sizeof(double));
    double *b=aligned_alloc(64,MAX_PAIRS*BPAIR_STRIDE*sizeof(double));
    double *c=aligned_alloc(64,MAX_PAIRS*CPAIR_STRIDE*sizeof(double));
    if (!a || !b || !c) return 4;
    for (size_t i=0;i<A_STRIDE;++i) a[i]=value();
    for (size_t i=0;i<MAX_PAIRS*BPAIR_STRIDE;++i) b[i]=value();
    for (size_t i=0;i<MAX_PAIRS*CPAIR_STRIDE;++i) c[i]=value();
    int checked=getenv("PROJECTION_SKIP_VERIFY") == NULL;
    if (checked && !verify(a,b)) return 5;
    double t0=seconds();
    for (size_t q=0;q<iters;++q) {
        if (mode==1) baseline(k,pairs,a,b,c,(double)beta);
        else candidate(k,pairs,a,b,c,(double)beta);
    }
    double t1=seconds(), checksum=0.0;
    for (size_t i=0;i<pairs*CPAIR_STRIDE;++i) checksum += c[i];
    sink_value += checksum;
    printf("mode=%s k=%zu beta=%d pairs=%zu iterations=%zu ns_per_schedule=%.6f checksum=%.17g verify=%s\n",
           argv[1],k,beta,pairs,iters,(t1-t0)*1e9/iters,checksum,
           checked ? "scalar_fma_bitwise" : "skipped");
    free(a); free(b); free(c);
    return 0;
}
