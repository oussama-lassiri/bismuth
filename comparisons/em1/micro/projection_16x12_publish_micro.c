#define main packed_kernel_main
#include "projection_16x12_full_micro.c"
#undef main

enum { OUT_SIZE = BLOCKS * SPN * 2 * 48 * 2 };

static void publish(const double *tile, double *out) {
    for (size_t block = 0; block < BLOCKS; ++block)
        for (size_t jp = 0; jp < SPN; ++jp)
            for (size_t panel = 0; panel < 2; ++panel)
                for (size_t col = 0; col < 6; ++col)
                    for (size_t lane = 0; lane < 8; ++lane) {
                        size_t e = 8*col + lane;
                        double p0 = tile[ci(block,jp,0,panel)+e];
                        double p1 = tile[ci(block,jp,1,panel)+e];
                        double p2 = tile[ci(block,jp,2,panel)+e];
                        size_t q = ((((block*SPN+jp)*2+panel)*48+e)*2);
                        out[q] = p0-p1;
                        out[q+1] = p2-p0-p1;
                    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr,"usage: %s baseline|candidate iterations\n",argv[0]);
        return 2;
    }
    int mode=!strcmp(argv[1],"baseline")?1:!strcmp(argv[1],"candidate")?2:0;
    size_t iters=strtoull(argv[2],0,10);
    if(!mode||!iters)return 3;
    double *a=aligned_alloc(64,A_SIZE*sizeof(double));
    double *b=aligned_alloc(64,B_SIZE*sizeof(double));
    double *c=aligned_alloc(64,C_SIZE*sizeof(double));
    double *d=aligned_alloc(64,C_SIZE*sizeof(double));
    double *x=aligned_alloc(64,OUT_SIZE*sizeof(double));
    double *y=aligned_alloc(64,OUT_SIZE*sizeof(double));
    if(!a||!b||!c||!d||!x||!y)return 4;
    for(size_t i=0;i<A_SIZE;++i)a[i]=value();
    for(size_t i=0;i<B_SIZE;++i)b[i]=value();
    for(size_t i=0;i<C_SIZE;++i)c[i]=d[i]=value();
    int checked=getenv("PROJECTION_SKIP_VERIFY")==NULL;
    if(checked) {
        baseline(a,b,c); candidate(a,b,d); publish(c,x); publish(d,y);
        if(!equal_bits(x,y,OUT_SIZE))return 5;
    }
    double t0=seconds();
    for(size_t q=0;q<iters;++q) {
        if(mode==1)baseline(a,b,c);else candidate(a,b,c);
        publish(c,x);
    }
    double t1=seconds(),sum=0.;
    for(size_t i=0;i<OUT_SIZE;++i)sum+=x[i];
    sink_value+=sum;
    printf("mode=%s iterations=%zu ns_per_schedule=%.6f checksum=%.17g verify=%s\n",
           argv[1],iters,(t1-t0)*1e9/iters,sum,checked?"bitwise_published":"skipped");
    free(a);free(b);free(c);free(d);free(x);free(y);
    return 0;
}
