#define main packed_kernel_main
#include "projection_16x12_full_micro.c"
#undef main

#include <math.h>

enum { N_FULL = 800, H_FULL = 400, OUT_SIZE = BLOCKS * SPN * 2 * 48 * 2,
       BANK_SIZE = N_FULL * N_FULL * 2, HM_SIZE = H_FULL * H_FULL * 2 };
static volatile double scan_sink;

static int imbal_pair_c(double re, double im) {
    double a=fabs(re), b=fabs(im);
    return a!=0. && b!=0. && (a>1e9*b || b>1e9*a);
}

__attribute__((noinline))
static void pack_a_scan(const double *hm, double *a) {
    double mr=0.,mi=0.; int sw=0;
    for(size_t panel=0;panel<2;++panel)
        for(size_t l=0;l<KS;++l)
            for(size_t i=0;i<8;++i) {
                size_t src=2*(l*H_FULL+8*panel+i);
                double re=hm[src],im=hm[src+1];
                a[ai(panel,0,l) + i]=re;
                a[ai(panel,1,l) + i]=im;
                a[ai(panel,2,l) + i]=re+im;
                if(fabs(re)>mr)mr=fabs(re);
                if(fabs(im)>mi)mi=fabs(im);
                sw|=imbal_pair_c(re,im);
            }
    scan_sink+=mr+mi+(double)sw;
}

__attribute__((noinline))
static void pack_b_scan(const double *bank, double *b) {
    double gmr=0.,gmi=0.; int gsw=0;
    for(size_t block=0;block<BLOCKS;++block)
        for(size_t jp=0;jp<SPN;++jp) {
            double mr=0.,mi=0.; int sw=0;
            for(size_t jj=0;jj<6;++jj) for(size_t l=0;l<KS;++l) {
                size_t col=6*jp+jj;
                double re=0.,im=0.;
                if(col<N_FULL) {
                    size_t src=2*((block*H_FULL+l)+N_FULL*col);
                    re=bank[src];im=bank[src+1];
                }
                b[bi(block,jp,0,l)+jj]=re;
                b[bi(block,jp,1,l)+jj]=im;
                b[bi(block,jp,2,l)+jj]=re+im;
                if(fabs(re)>mr)mr=fabs(re);
                if(fabs(im)>mi)mi=fabs(im);
                sw|=imbal_pair_c(re,im);
            }
            if(mr>gmr)gmr=mr;
            if(mi>gmi)gmi=mi;
            gsw|=sw;
        }
    scan_sink+=gmr+gmi+(double)gsw;
}

static void publish(const double *tile, double *out) {
    for(size_t block=0;block<BLOCKS;++block)
        for(size_t jp=0;jp<SPN;++jp)
            for(size_t panel=0;panel<2;++panel)
                for(size_t col=0;col<6;++col)
                    for(size_t lane=0;lane<8;++lane) {
                        size_t e=8*col+lane;
                        double p0=tile[ci(block,jp,0,panel)+e];
                        double p1=tile[ci(block,jp,1,panel)+e];
                        double p2=tile[ci(block,jp,2,panel)+e];
                        size_t q=((((block*SPN+jp)*2+panel)*48+e)*2);
                        out[q]=p0-p1;out[q+1]=p2-p0-p1;
                    }
}

static void pipeline(int mode,const double *hm,const double *bank,double *a,double *b,double *tile,double *out) {
    pack_a_scan(hm,a);pack_b_scan(bank,b);
    if(mode==1)baseline(a,b,tile);else candidate(a,b,tile);
    publish(tile,out);
}

int main(int argc,char **argv) {
    if(argc!=3){fprintf(stderr,"usage: %s baseline|candidate iterations\n",argv[0]);return 2;}
    int mode=!strcmp(argv[1],"baseline")?1:!strcmp(argv[1],"candidate")?2:0;
    size_t iters=strtoull(argv[2],0,10);if(!mode||!iters)return 3;
    double *hm=aligned_alloc(64,HM_SIZE*sizeof(double)),*bank=aligned_alloc(64,BANK_SIZE*sizeof(double));
    double *a=aligned_alloc(64,A_SIZE*sizeof(double)),*b=aligned_alloc(64,B_SIZE*sizeof(double));
    double *c=aligned_alloc(64,C_SIZE*sizeof(double)),*d=aligned_alloc(64,C_SIZE*sizeof(double));
    double *x=aligned_alloc(64,OUT_SIZE*sizeof(double)),*y=aligned_alloc(64,OUT_SIZE*sizeof(double));
    if(!hm||!bank||!a||!b||!c||!d||!x||!y)return 4;
    for(size_t i=0;i<HM_SIZE;++i)hm[i]=value();
    for(size_t i=0;i<BANK_SIZE;++i)bank[i]=value();
    int checked=getenv("PROJECTION_SKIP_VERIFY")==NULL;
    if(checked){pipeline(1,hm,bank,a,b,c,x);pipeline(2,hm,bank,a,b,d,y);if(!equal_bits(x,y,OUT_SIZE))return 5;}
    double t0=seconds();for(size_t q=0;q<iters;++q)pipeline(mode,hm,bank,a,b,c,x);double t1=seconds(),sum=0.;
    for(size_t i=0;i<OUT_SIZE;++i)sum+=x[i];
    sink_value+=sum;
    printf("mode=%s iterations=%zu ns_per_pipeline=%.6f checksum=%.17g scan=%.17g verify=%s\n",argv[1],iters,(t1-t0)*1e9/iters,sum,scan_sink,checked?"bitwise_published":"skipped");
    free(hm);free(bank);free(a);free(b);free(c);free(d);free(x);free(y);return 0;
}
