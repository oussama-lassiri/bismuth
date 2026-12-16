#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#include <dlfcn.h>

// Measures exact time of FP64 Schur, FP32 Schur, Scaled-FP16 Schur, and L2 persistence on Em1 48x24^3!
typedef struct { float d[2][6]; float u[2][15][2]; } Clover32;
typedef struct { double d[2][6]; double u[2][15][2]; } Clover64;

int main() {
    void *h = dlopen("target/release/libdirac_gpu.so", RTLD_NOW);
    auto create = (void*(*)(int,int,int,int,const float*,const Clover32*,const Clover32*,const double*,const Clover64*,const Clover64*,const int*,const int*,const uint8_t*))dlsym(h, "dirac_gpu_create");
    auto destroy = (void(*)(void*))dlsym(h, "dirac_gpu_destroy");
    auto bench = (int(*)(void*,int,int,int,const float*,float*,double*))dlsym(h, "dirac_gpu_bench_schur");
    auto solve = (int(*)(void*,int,int,double,int,const double*,double*,int*,int*,double*))dlsym(h, "dirac_gpu_solve_schur_f64");

    int lt=48, lx=24, ly=24, lz=24, vol=lt*lx*ly*lz, half=vol/2;
    float *l32 = (float*)calloc((size_t)vol*48, 4); double *l64 = (double*)calloc((size_t)vol*48, 8);
    Clover32 *c32 = (Clover32*)calloc(vol, sizeof(Clover32)); Clover64 *c64 = (Clover64*)calloc(vol, sizeof(Clover64));
    int *fwd = (int*)calloc((size_t)vol*4, 4), *bwd = (int*)calloc((size_t)vol*4, 4); uint8_t *tw = (uint8_t*)calloc(vol, 1);
    for (int i=0;i<vol;i++) {
        for (int mu=0;mu<4;mu++) { l32[((size_t)i*4+mu)*12]=1; l32[((size_t)i*4+mu)*12+8]=1; l64[((size_t)i*4+mu)*12]=1; l64[((size_t)i*4+mu)*12+8]=1; fwd[i*4+mu]=(i+1)%half; bwd[i*4+mu]=(i+half-1)%half; }
        for (int s=0;s<2;s++) for (int k=0;k<6;k++) { c32[i].d[s][k]=4.15f; c64[i].d[s][k]=4.15; }
    }
    void *ctx = create(lt,lx,ly,lz,l32,c32,c32,l64,c64,c64,fwd,bwd,tw);
    for (int R : {8, 16}) {
        float *hx = (float*)calloc((size_t)half*24*R, 4);
        double ms32=0, ms16=0;
        bench(ctx, R, 0, 10, hx, nullptr, &ms32);
        bench(ctx, R, 1, 10, hx, nullptr, &ms16);
        // Time 1 FP64 Schur via solve(max_iters=0) vs solve(max_iters=2)
        double *bt = (double*)calloc((size_t)half*24*R, 8), *xe = (double*)calloc((size_t)half*24*R, 8);
        bt[0] = 1.0; int mv=0, rst=0; double g0=0, g2=0;
        solve(ctx, R, 4, 1e-10, 0, bt, xe, &mv, &rst, &g0); // warmup + 0-iter
        solve(ctx, R, 4, 1e-10, 0, bt, xe, &mv, &rst, &g0);
        solve(ctx, R, 4, 1e-10, 2, bt, xe, &mv, &rst, &g2); // 1 restart (2 poly4 iters + 1 FP64 check)
        printf("Em1 R=%2d: FP32=%.2f ms (%.3f/RHS) | FP16=%.2f ms (%.3f/RHS) | 0-it=%.2f ms | 2-it+1f64=%.2f ms\n",
               R, ms32, ms32/R, ms16, ms16/R, g0, g2);
        free(hx); free(bt); free(xe);
    }
    destroy(ctx);
    free(l32); free(l64); free(c32); free(c64); free(fwd); free(bwd); free(tw);
    return 0;
}
