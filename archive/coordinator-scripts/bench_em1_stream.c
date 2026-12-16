#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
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
    void* (*alloc_pin)(size_t) = dlsym(h, "dirac_gpu_alloc_pinned");
    void (*free_pin)(void*) = dlsym(h, "dirac_gpu_free_pinned");
    int (*solve_full)(void*,int,int,double,int,const double*,const double*,double*,double*,double*,int*,int*,double*) = dlsym(h, "dirac_gpu_solve_full_f64");
    int (*solve_stream)(void*,int,int,int,double,int,const double*const*,double*const*,double*,double*) = dlsym(h, "dirac_gpu_solve_stream_f64");
    assert(create && destroy && rel_ws && alloc_pin && free_pin && solve_full && solve_stream);

    int lt=48, lx=24, ly=24, lz=24, vol=lt*lx*ly*lz, half=vol/2, R=16;
    float *l32 = calloc((size_t)vol*48, 4); double *l64 = calloc((size_t)vol*48, 8);
    Clover32 *c32 = calloc(vol, sizeof(Clover32)); Clover64 *c64 = calloc(vol, sizeof(Clover64));
    int *fwd = calloc((size_t)vol*4, 4), *bwd = calloc((size_t)vol*4, 4); uint8_t *tw = calloc(vol, 1);
    // Rough-ish deterministic SU(3) phases + proper 4D neighbor tables for realistic Em1 connectivity
    int dims[4] = {lt, lx, ly, lz};
    int *eo_of_lex = malloc((size_t)vol * 4);
    int ec = 0, oc = 0;
    for (int t=0;t<lt;t++) for (int x=0;x<lx;x++) for (int y=0;y<ly;y++) for (int z=0;z<lz;z++) {
        int lex = ((t*lx+x)*ly+y)*lz+z;
        eo_of_lex[lex] = ((t+x+y+z)&1) ? (half + oc++) : (ec++);
    }
    for (int t=0;t<lt;t++) for (int x=0;x<lx;x++) for (int y=0;y<ly;y++) for (int z=0;z<lz;z++) {
        int lex = ((t*lx+x)*ly+y)*lz+z, id = eo_of_lex[lex];
        int c[4] = {t,x,y,z};
        if (t == lt-1) tw[id] |= 1;
        if (t == 0) tw[id] |= 2;
        for (int mu=0; mu<4; ++mu) {
            int cf[4]={c[0],c[1],c[2],c[3]}, cb[4]={c[0],c[1],c[2],c[3]};
            cf[mu] = (cf[mu]+1)%dims[mu]; cb[mu] = (cb[mu]+dims[mu]-1)%dims[mu];
            int lf = ((cf[0]*lx+cf[1])*ly+cf[2])*lz+cf[3];
            int lb = ((cb[0]*lx+cb[1])*ly+cb[2])*lz+cb[3];
            fwd[id*4+mu] = eo_of_lex[lf] % half;
            bwd[id*4+mu] = eo_of_lex[lb] % half;
            double th = 0.27 * ((id * 7 + mu * 13) % 19 - 9) / 9.0;
            double cs = cos(th), sn = sin(th);
            l64[((size_t)id*4+mu)*12+0] = cs; l64[((size_t)id*4+mu)*12+1] = sn;
            l64[((size_t)id*4+mu)*12+8] = cs; l64[((size_t)id*4+mu)*12+9] = -sn;
            l32[((size_t)id*4+mu)*12+0] = (float)cs; l32[((size_t)id*4+mu)*12+1] = (float)sn;
            l32[((size_t)id*4+mu)*12+8] = (float)cs; l32[((size_t)id*4+mu)*12+9] = (float)-sn;
        }
        for (int s=0; s<2; ++s) for (int k=0; k<6; ++k) { c32[id].d[s][k]=4.15f; c64[id].d[s][k]=4.15; }
    }
    free(eo_of_lex);
    // Invert clover diag for cl_inv
    Clover32 *ci32 = calloc(vol, sizeof(Clover32)); Clover64 *ci64 = calloc(vol, sizeof(Clover64));
    for (int i=0;i<vol;i++) for (int s=0;s<2;s++) for (int k=0;k<6;k++) { ci32[i].d[s][k]=1.0f/4.15f; ci64[i].d[s][k]=1.0/4.15; }

    void *ctx = create(lt,lx,ly,lz,l32,c32,ci32,l64,c64,ci64,fwd,bwd,tw); assert(ctx);
    size_t nf = (size_t)half * 24 * R;
    int nb = 4;
    const double *hb[4]; double *hx[4];
    for (int b=0; b<nb; ++b) {
        double *pb = (double*)alloc_pin(2*nf*8); assert(pb);
        double *px = (double*)alloc_pin(2*nf*8); assert(px);
        memset(pb, 0, 2*nf*8);
        for (size_t i = 0; i < 2*nf; i += 31) pb[i] = ((double)((i+b)%17) - 8.0) * 0.1;
        hb[b] = pb; hx[b] = px;
    }
    // Warmup 1 batch so persistent workspace is allocated
    double mres=0, gms=0, tot_ms=0; int mv=0, rst=0;
    int rc = solve_full(ctx, R, 4, 1e-10, 400, hb[0], hb[0]+nf, hx[0], hx[0]+nf, &mres, &mv, &rst, &gms);
    printf("Warmup solve_full: rc=%d gpu_solve=%.2f ms/RHS it=%d rst=%d max_true_res=%.2e\n", rc, gms/R, mv, rst, mres);
    assert(rc == 0);

    // Measure 4-batch overlapped stream (64 full Em1 RHS!)
    rc = solve_stream(ctx, nb, R, 4, 1e-10, 400, hb, hx, &mres, &tot_ms);
    printf("Em1 4-batch stream (64 RHS, warm ws): rc=%d total=%.2f ms (%.2f ms/RHS) max_true_res=%.2e\n",
           rc, tot_ms, tot_ms/(nb*R), mres);
    assert(rc == 0);

    // Measure 2nd 4-batch stream (fully warm ws_stage64 too!)
    rc = solve_stream(ctx, nb, R, 4, 1e-10, 400, hb, hx, &mres, &tot_ms);
    printf("Em1 4-batch stream #2 (fully warm) : rc=%d total=%.2f ms (%.2f ms/RHS) max_true_res=%.2e\n",
           rc, tot_ms, tot_ms/(nb*R), mres);
    assert(rc == 0);

    rel_ws(ctx);
    for (int b=0; b<nb; ++b) { free_pin((void*)hb[b]); free_pin(hx[b]); }
    destroy(ctx);
    free(l32); free(l64); free(c32); free(c64); free(ci32); free(ci64); free(fwd); free(bwd); free(tw);
    return 0;
}
