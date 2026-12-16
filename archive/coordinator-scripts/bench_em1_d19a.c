#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include <dlfcn.h>

typedef struct { float d[2][6]; float u[2][15][2]; } Clover32;
typedef struct { double d[2][6]; double u[2][15][2]; } Clover64;
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }

int main(void) {
    void *h = dlopen("target/release/libdirac_gpu.so", RTLD_NOW); assert(h);
    void* (*create)(int,int,int,int,const float*,const Clover32*,const Clover32*,const double*,const Clover64*,const Clover64*,const int*,const int*,const uint8_t*) = dlsym(h, "dirac_gpu_create");
    void (*destroy)(void*) = dlsym(h, "dirac_gpu_destroy");
    void (*rel_ws)(void*) = dlsym(h, "dirac_gpu_release_workspace");
    int (*solve)(void*,int,int,double,int,const double*,double*,int*,int*,double*) = dlsym(h, "dirac_gpu_solve_schur_f64");
    assert(create && destroy && rel_ws && solve);

    int lt=48, lx=24, ly=24, lz=24, vol=lt*lx*ly*lz, half=vol/2, R=16;
    float *l32 = calloc((size_t)vol*48, 4); double *l64 = calloc((size_t)vol*48, 8);
    Clover32 *c32 = calloc(vol, sizeof(Clover32)); Clover64 *c64 = calloc(vol, sizeof(Clover64));
    int *fwd = calloc((size_t)vol*4, 4), *bwd = calloc((size_t)vol*4, 4); uint8_t *tw = calloc(vol, 1);
    for (int i = 0; i < vol; ++i) {
        for (int mu = 0; mu < 4; ++mu) { l32[((size_t)i*4+mu)*12+0]=1; l32[((size_t)i*4+mu)*12+8]=1; l64[((size_t)i*4+mu)*12+0]=1; l64[((size_t)i*4+mu)*12+8]=1; }
        for (int s = 0; s < 2; ++s) for (int k = 0; k < 6; ++k) { c32[i].d[s][k]=4.15f; c64[i].d[s][k]=4.15; }
    }
    void *ctx = create(lt,lx,ly,lz,l32,c32,c32,l64,c64,c64,fwd,bwd,tw); assert(ctx);
    size_t nf = (size_t)half * 24 * R;
    double *bt = calloc(nf, 8), *xe = calloc(nf, 8);
    for (size_t i = 0; i < nf; i += 97) bt[i] = 1.0;

    for (int b = 0; b < 3; ++b) {
        int mv=0, rst=0; double gms=0;
        double t0 = now_ms();
        int rc = solve(ctx, R, 4, 1e-10, 400, bt, xe, &mv, &rst, &gms);
        double wms = now_ms() - t0;
        printf("Em1 batch %d: rc=%d wall=%.2f ms (%.2f ms/RHS) | gpu_solve=%.2f ms (%.2f ms/RHS) | overhead=%.2f ms/RHS | it=%d rst=%d\n",
               b, rc, wms, wms/R, gms, gms/R, (wms-gms)/R, mv, rst);
        assert(rc == 0);
    }
    rel_ws(ctx);
    destroy(ctx);
    free(l32); free(l64); free(c32); free(c64); free(fwd); free(bwd); free(tw); free(bt); free(xe);
    return 0;
}
