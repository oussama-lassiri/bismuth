#define _GNU_SOURCE
#include <immintrin.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TILE = 240, PLANE = 48, K = 384, MAX_K = 512 };
static volatile double sink_value;

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) abort();
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint64_t rng = UINT64_C(0x87a5d933c4518e27);
static double next_value(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (double)(int64_t)rng * 0x1p-63;
}

__attribute__((noinline, target("avx512f,fma")))
static void separate(size_t k, const double *a0, const double *a1,
                     const double *a2, const double *b, double *c0,
                     double *c1, double *c2, size_t ldc, double beta) {
    __m512d x[6] = {0}, y[6] = {0}, z[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8*p);
        __m512d v = _mm512_loadu_pd(a1 + 8*p);
        __m512d q = _mm512_loadu_pd(a2 + 8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u,w,x[j]);
            y[j] = _mm512_fmadd_pd(v,w,y[j]);
            z[j] = _mm512_fmadd_pd(q,w,z[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + 8*j, *v = c1 + 8*j, *q = c2 + 8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]); _mm512_storeu_pd(q,z[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
            _mm512_storeu_pd(q,_mm512_add_pd(z[j],_mm512_loadu_pd(q)));
        }
    }
    (void)ldc;
}

__attribute__((noinline, target("avx512f,fma")))
static void unrolled2(size_t k, const double *a0, const double *a1,
                      const double *a2, const double *b, double *c0,
                      double *c1, double *c2, size_t ldc, double beta) {
    __m512d x[6] = {0}, y[6] = {0}, z[6] = {0};
#define STEP(P) do { \
        __m512d u = _mm512_loadu_pd(a0 + 8*(P)); \
        __m512d v = _mm512_loadu_pd(a1 + 8*(P)); \
        __m512d q = _mm512_loadu_pd(a2 + 8*(P)); \
        for (size_t j = 0; j < 6; ++j) { \
            __m512d w = _mm512_set1_pd(b[6*(P)+j]); \
            x[j] = _mm512_fmadd_pd(u,w,x[j]); \
            y[j] = _mm512_fmadd_pd(v,w,y[j]); \
            z[j] = _mm512_fmadd_pd(q,w,z[j]); \
        } \
    } while (0)
    size_t p = 0;
    for (; p + 1 < k; p += 2) { STEP(p); STEP(p + 1); }
    if (p < k) STEP(p);
#undef STEP
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + 8*j, *v = c1 + 8*j, *q = c2 + 8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]); _mm512_storeu_pd(q,z[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
            _mm512_storeu_pd(q,_mm512_add_pd(z[j],_mm512_loadu_pd(q)));
        }
    }
    (void)ldc;
}

__attribute__((noinline, target("avx512f,fma")))
static void derived(size_t k, const double *a0, const double *a1,
                    const double *a2, const double *b, double *c0,
                    double beta) {
    __m512d x[6] = {0}, y[6] = {0}, z[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8*p);
        __m512d v = _mm512_loadu_pd(a1 + 8*p);
        __m512d q = _mm512_loadu_pd(a2 + 8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u,w,x[j]);
            y[j] = _mm512_fmadd_pd(v,w,y[j]);
            z[j] = _mm512_fmadd_pd(q,w,z[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + 8*j, *v = c0 + TILE + 8*j, *q = c0 + 2*TILE + 8*j;
        if (beta == 0.0) {
            _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]); _mm512_storeu_pd(q,z[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
            _mm512_storeu_pd(q,_mm512_add_pd(z[j],_mm512_loadu_pd(q)));
        }
    }
}

static int bits_equal(const double *x, const double *y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint64_t a, b; memcpy(&a,x+i,8); memcpy(&b,y+i,8);
        if (a != b) { fprintf(stderr,"bit mismatch at %zu: %016" PRIx64 " %016" PRIx64 "\n",i,a,b); return 0; }
    }
    return 1;
}

__attribute__((noinline, optimize("no-tree-vectorize")))
static void scalar_reference(size_t k, const double *a0, const double *a1,
                             const double *a2, const double *b, double *c0,
                             double *c1, double *c2, double beta) {
    double x[3][6][8] = {{{0}}};
    const double *a[3] = {a0,a1,a2};
    double *c[3] = {c0,c1,c2};
    for (size_t p = 0; p < k; ++p) for (size_t j = 0; j < 6; ++j)
        for (size_t q = 0; q < 3; ++q) for (size_t i = 0; i < 8; ++i)
            x[q][j][i] = fma(a[q][8*p+i],b[6*p+j],x[q][j][i]);
    for (size_t q = 0; q < 3; ++q) for (size_t j = 0; j < 6; ++j)
        for (size_t i = 0; i < 8; ++i)
            c[q][8*j+i] = beta == 0.0 ? x[q][j][i] : x[q][j][i] + c[q][8*j+i];
}

static int verify(const double *a, const double *b) {
    double x[3*TILE], y[3*TILE], z[3*TILE], r[3*TILE];
    for (size_t k = 1; k <= MAX_K; ++k) for (int beta = 0; beta <= 1; ++beta) {
        for (size_t i = 0; i < 3*TILE; ++i) x[i] = y[i] = z[i] = r[i] = next_value();
        separate(k,a,a+8*MAX_K,a+16*MAX_K,b,x+PLANE,x+TILE+PLANE,x+2*TILE+PLANE,8,(double)beta);
        derived(k,a,a+8*MAX_K,a+16*MAX_K,b,y+PLANE,(double)beta);
        unrolled2(k,a,a+8*MAX_K,a+16*MAX_K,b,z+PLANE,z+TILE+PLANE,z+2*TILE+PLANE,8,(double)beta);
        scalar_reference(k,a,a+8*MAX_K,a+16*MAX_K,b,r+PLANE,r+TILE+PLANE,r+2*TILE+PLANE,(double)beta);
        if (!bits_equal(x,y,3*TILE) || !bits_equal(x,z,3*TILE) || !bits_equal(x,r,3*TILE)) return 0;
    }
    return 1;
}

static int verify_special(void) {
    static const size_t ks[] = {1,2,3,383,384,385,511,512};
    double *a = aligned_alloc(64,24*MAX_K*sizeof(double));
    double *b = aligned_alloc(64,6*MAX_K*sizeof(double));
    if (!a || !b) return 0;
    double x[3*TILE], r[3*TILE];
    for (int pattern = 0; pattern < 3; ++pattern) {
        for (size_t i = 0; i < 24*MAX_K; ++i) {
            if (pattern == 0) {
                uint64_t bits[] = {0,UINT64_C(1)<<63,1,(UINT64_C(1)<<63)|1};
                memcpy(a+i,&bits[i%4],8);
            } else if (pattern == 1) {
                a[i] = ldexp((i&1) ? -1.0 : 1.0,(int)(i%19)-9);
            } else {
                a[i] = i%7 ? ((i&1) ? -1e145 : 1e145) : ((i&1) ? -1e-145 : 1e-145);
            }
        }
        for (size_t i = 0; i < 6*MAX_K; ++i) {
            if (pattern == 0) {
                uint64_t bits[] = {1,(UINT64_C(1)<<63)|1,0,UINT64_C(1)<<63};
                memcpy(b+i,&bits[i%4],8);
            } else if (pattern == 1) {
                b[i] = ldexp((i%3) ? -1.0 : 1.0,(int)(i%17)-8);
            } else {
                b[i] = i%5 ? ((i&1) ? 1e145 : -1e145) : ((i&1) ? DBL_TRUE_MIN : -DBL_TRUE_MIN);
            }
        }
        for (size_t ci = 0; ci < sizeof ks/sizeof *ks; ++ci) for (int beta = 0; beta <= 1; ++beta) {
            for (size_t i = 0; i < 3*TILE; ++i) {
                uint64_t bits = i&1 ? UINT64_C(1)<<63 : 0;
                memcpy(x+i,&bits,8); memcpy(r+i,&bits,8);
            }
            separate(ks[ci],a,a+8*MAX_K,a+16*MAX_K,b,x+PLANE,x+TILE+PLANE,x+2*TILE+PLANE,8,(double)beta);
            scalar_reference(ks[ci],a,a+8*MAX_K,a+16*MAX_K,b,r+PLANE,r+TILE+PLANE,r+2*TILE+PLANE,(double)beta);
            if (!bits_equal(x,r,3*TILE)) { free(a); free(b); return 0; }
        }
    }
    free(a); free(b); return 1;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr,"usage: %s separate|derived|unrolled2 iterations\n",argv[0]); return 2; }
    size_t iters = strtoull(argv[2],0,10);
    double *a = aligned_alloc(64,24*MAX_K*sizeof(double));
    double *b = aligned_alloc(64,6*MAX_K*sizeof(double));
    double *c = aligned_alloc(64,3*TILE*sizeof(double));
    if (!a || !b || !c) return 3;
    for (size_t i = 0; i < 24*MAX_K; ++i) a[i] = next_value();
    for (size_t i = 0; i < 6*MAX_K; ++i) b[i] = next_value();
    if (!verify(a,b) || !verify_special()) return 4;
    for (size_t i = 0; i < 3*TILE; ++i) c[i] = next_value();
    int mode = strcmp(argv[1],"derived") == 0 ? 1 : strcmp(argv[1],"unrolled2") == 0 ? 2 : 0;
    if (!mode && strcmp(argv[1],"separate") != 0) return 5;
    double t0 = now();
    for (size_t q = 0; q < iters; ++q) {
        if (mode == 1) derived(K,a,a+8*MAX_K,a+16*MAX_K,b,c+PLANE,1.0);
        else if (mode == 2) unrolled2(K,a,a+8*MAX_K,a+16*MAX_K,b,c+PLANE,c+TILE+PLANE,c+2*TILE+PLANE,8,1.0);
        else separate(K,a,a+8*MAX_K,a+16*MAX_K,b,c+PLANE,c+TILE+PLANE,c+2*TILE+PLANE,8,1.0);
    }
    double t1 = now(), sum = 0.0;
    for (size_t i = 0; i < 3*TILE; ++i) sum += c[i];
    sink_value += sum;
    printf("mode=%s iterations=%zu ns_per_call=%.6f checksum=%.17g verify=bitwise\n",argv[1],iters,(t1-t0)*1e9/iters,sum);
    free(a); free(b); free(c);
    return 0;
}
