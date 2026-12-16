#define _GNU_SOURCE
#include <immintrin.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PLANES = 3, BLOCKS = 2 };
static uint64_t state = UINT64_C(0xb72d91e45ac6038f);
static volatile double sink_value;

static double value(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (double)(int64_t)state * 0x1p-63;
}
static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) abort();
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

__attribute__((noinline, target("avx512f,fma")))
static void k16x6(size_t k, const double *a0, const double *a1, const double *b,
                  double *c0, double *c1, double beta) {
    __m512d x[6] = {0}, y[6] = {0};
    for (size_t p = 0; p < k; ++p) {
        __m512d u = _mm512_loadu_pd(a0 + 8*p), v = _mm512_loadu_pd(a1 + 8*p);
        for (size_t j = 0; j < 6; ++j) {
            __m512d w = _mm512_set1_pd(b[6*p+j]);
            x[j] = _mm512_fmadd_pd(u,w,x[j]); y[j] = _mm512_fmadd_pd(v,w,y[j]);
        }
    }
    for (size_t j = 0; j < 6; ++j) {
        double *u = c0 + 8*j, *v = c1 + 8*j;
        if (beta == 0.) {
            _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]);
        } else {
            _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
            _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
        }
    }
}

__attribute__((noinline, target("avx512f,fma")))
static void k16x12(size_t k, const double *a0, const double *a1,
                   const double *b0, const double *b1,
                   double *c00, double *c10, double *c01, double *c11,
                   double beta) {
    __m512d x0={0},x1={0},x2={0},x3={0},x4={0},x5={0},x6={0},x7={0},x8={0},x9={0},x10={0},x11={0};
    __m512d y0={0},y1={0},y2={0},y3={0},y4={0},y5={0},y6={0},y7={0},y8={0},y9={0},y10={0},y11={0};
#define F(J,B) do { __m512d w=_mm512_set1_pd((B)[6*p+((J)%6)]); x##J=_mm512_fmadd_pd(u,w,x##J); y##J=_mm512_fmadd_pd(v,w,y##J); } while (0)
    for (size_t p = 0; p < k; ++p) {
        __m512d u=_mm512_loadu_pd(a0+8*p), v=_mm512_loadu_pd(a1+8*p);
        F(0,b0);F(1,b0);F(2,b0);F(3,b0);F(4,b0);F(5,b0);
        F(6,b1);F(7,b1);F(8,b1);F(9,b1);F(10,b1);F(11,b1);
    }
#undef F
#define S(J,C0,C1) do { double *u=(C0)+8*((J)%6), *v=(C1)+8*((J)%6); if(beta==0.) { _mm512_storeu_pd(u,x##J); _mm512_storeu_pd(v,y##J); } else { _mm512_storeu_pd(u,_mm512_add_pd(x##J,_mm512_loadu_pd(u))); _mm512_storeu_pd(v,_mm512_add_pd(y##J,_mm512_loadu_pd(v))); } } while (0)
    S(0,c00,c10);S(1,c00,c10);S(2,c00,c10);S(3,c00,c10);S(4,c00,c10);S(5,c00,c10);
    S(6,c01,c11);S(7,c01,c11);S(8,c01,c11);S(9,c01,c11);S(10,c01,c11);S(11,c01,c11);
#undef S
}

static size_t ai(size_t panel,size_t plane,size_t k0,size_t ks) { return (panel*PLANES+plane)*8*ks+8*k0; }
static size_t bi(size_t block,size_t jp,size_t plane,size_t k0,size_t spn,size_t ks) { return ((block*spn+jp)*PLANES+plane)*6*ks+6*k0; }
static size_t ci(size_t block,size_t jp,size_t plane,size_t panel,size_t spn) { return (((block*spn+jp)*PLANES+plane)*2+panel)*48; }

static void baseline(const double *a,const double *b,double *c,size_t ks,size_t kg,size_t spn) {
    for(size_t block=0;block<BLOCKS;++block) for(size_t jp=0;jp<spn;++jp)
        for(size_t plane=0;plane<PLANES;++plane) for(size_t k0=0;k0<ks;k0+=kg) {
            size_t kk = kg < ks-k0 ? kg : ks-k0;
            k16x6(kk,a+ai(0,plane,k0,ks),a+ai(1,plane,k0,ks),b+bi(block,jp,plane,k0,spn,ks),c+ci(block,jp,plane,0,spn),c+ci(block,jp,plane,1,spn),(double)(k0>0));
        }
}
static void candidate(const double *a,const double *b,double *c,size_t ks,size_t kg,size_t spn) {
    for(size_t block=0;block<BLOCKS;++block) {
        size_t jp=0;
        for(;jp+1<spn;jp+=2) for(size_t plane=0;plane<PLANES;++plane) for(size_t k0=0;k0<ks;k0+=kg) {
            size_t kk=kg<ks-k0?kg:ks-k0;
            k16x12(kk,a+ai(0,plane,k0,ks),a+ai(1,plane,k0,ks),b+bi(block,jp,plane,k0,spn,ks),b+bi(block,jp+1,plane,k0,spn,ks),c+ci(block,jp,plane,0,spn),c+ci(block,jp,plane,1,spn),c+ci(block,jp+1,plane,0,spn),c+ci(block,jp+1,plane,1,spn),(double)(k0>0));
        }
        for(;jp<spn;++jp) for(size_t plane=0;plane<PLANES;++plane) for(size_t k0=0;k0<ks;k0+=kg) {
            size_t kk=kg<ks-k0?kg:ks-k0;
            k16x6(kk,a+ai(0,plane,k0,ks),a+ai(1,plane,k0,ks),b+bi(block,jp,plane,k0,spn,ks),c+ci(block,jp,plane,0,spn),c+ci(block,jp,plane,1,spn),(double)(k0>0));
        }
    }
}
static int equal_bits(const double *x,const double *y,size_t n) {
    for(size_t i=0;i<n;++i) { uint64_t a,b; memcpy(&a,x+i,8); memcpy(&b,y+i,8); if(a!=b) { fprintf(stderr,"mismatch index=%zu lhs=%016"PRIx64" rhs=%016"PRIx64"\n",i,a,b); return 0; } }
    return 1;
}

int main(int argc,char **argv) {
    if(argc!=5) { fprintf(stderr,"usage: %s baseline|candidate h slab_width iterations\n",argv[0]); return 2; }
    int mode=!strcmp(argv[1],"baseline")?1:!strcmp(argv[1],"candidate")?2:0;
    size_t ks=strtoull(argv[2],0,10), width=strtoull(argv[3],0,10), iters=strtoull(argv[4],0,10);
    if(!mode||!ks||!width||!iters) return 3;
    size_t groups=(ks+383)/384, kg=(ks+groups-1)/groups, spn=(width+5)/6;
    size_t as=2*PLANES*8*ks, bs=BLOCKS*spn*PLANES*6*ks, cs=BLOCKS*spn*PLANES*2*48;
    double *a=aligned_alloc(64,as*sizeof(double)), *b=aligned_alloc(64,bs*sizeof(double)), *c=aligned_alloc(64,cs*sizeof(double)), *d=aligned_alloc(64,cs*sizeof(double));
    if(!a||!b||!c||!d) return 4;
    for(size_t i=0;i<as;++i)a[i]=value();
    for(size_t i=0;i<bs;++i)b[i]=value();
    for(size_t i=0;i<cs;++i)c[i]=d[i]=value();
    int checked=getenv("PROJECTION_SKIP_VERIFY")==NULL;
    if(checked) { baseline(a,b,c,ks,kg,spn); candidate(a,b,d,ks,kg,spn); if(!equal_bits(c,d,cs))return 5; for(size_t i=0;i<cs;++i)c[i]=value(); }
    double t0=seconds(); for(size_t q=0;q<iters;++q) { if(mode==1)baseline(a,b,c,ks,kg,spn); else candidate(a,b,c,ks,kg,spn); } double t1=seconds(),sum=0.;
    for(size_t i=0;i<cs;++i)sum+=c[i];
    sink_value+=sum;
    printf("mode=%s h=%zu width=%zu spn=%zu kg=%zu iterations=%zu ns_per_schedule=%.6f checksum=%.17g verify=%s\n",argv[1],ks,width,spn,kg,iters,(t1-t0)*1e9/iters,sum,checked?"bitwise_baseline":"skipped");
    free(a);free(b);free(c);free(d); return 0;
}
