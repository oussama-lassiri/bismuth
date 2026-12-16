#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <dlfcn.h>

// Quick exact stage micro-profiler for Em1 48x24^3 R=16 on RTX 5080 (including L2 persistence test!)
typedef struct { float d[2][6]; float u[2][15][2]; } Clover32;
typedef struct { double d[2][6]; double u[2][15][2]; } Clover64;

int main() {
    void *h = dlopen("target/release/libdirac_gpu.so", RTLD_NOW);
    auto create = (void*(*)(int,int,int,int,const float*,const Clover32*,const Clover32*,const double*,const Clover64*,const Clover64*,const int*,const int*,const uint8_t*))dlsym(h, "dirac_gpu_create");
    auto destroy = (void(*)(void*))dlsym(h, "dirac_gpu_destroy");
    auto bench = (int(*)(void*,int,int,int,const float*,float*,double*))dlsym(h, "dirac_gpu_bench_schur");

    int lt=48, lx=24, ly=24, lz=24, vol=lt*lx*ly*lz, half=vol/2;
    float *l32 = (float*)calloc((size_t)vol*48, 4); double *l64 = (double*)calloc((size_t)vol*48, 8);
    Clover32 *c32 = (Clover32*)calloc(vol, sizeof(Clover32)); Clover64 *c64 = (Clover64*)calloc(vol, sizeof(Clover64));
    int *fwd = (int*)calloc((size_t)vol*4, 4), *bwd = (int*)calloc((size_t)vol*4, 4); uint8_t *tw = (uint8_t*)calloc(vol, 1);
    for (int i=0;i<vol;i++) {
        for (int mu=0;mu<4;mu++) { l32[((size_t)i*4+mu)*12]=1; l32[((size_t)i*4+mu)*12+8]=1; l64[((size_t)i*4+mu)*12]=1; l64[((size_t)i*4+mu)*12+8]=1; fwd[i*4+mu]=(i+1)%half; bwd[i*4+mu]=(i+half-1)%half; }
        for (int s=0;s<2;s++) for (int k=0;k<6;k++) { c32[i].d[s][k]=4.15f; c64[i].d[s][k]=4.15; }
    }
    void *ctx = create(lt,lx,ly,lz,l32,c32,c32,l64,c64,c64,fwd,bwd,tw);
    float *hx = (float*)calloc((size_t)half*24*16, 4);
    double ms_fp32=0, ms_fp16=0;
    bench(ctx, 16, 0, 10, hx, nullptr, &ms_fp32);
    bench(ctx, 16, 1, 10, hx, nullptr, &ms_fp16);
    printf("Em1 48x24^3 R=16 Schur: FP32=%.3f ms (%.3f ms/RHS) | Scaled-FP16=%.3f ms (%.3f ms/RHS)\n",
           ms_fp32, ms_fp32/16, ms_fp16, ms_fp16/16);
    destroy(ctx);
    free(hx); free(l32); free(l64); free(c32); free(c64); free(fwd); free(bwd); free(tw);
    return 0;
}
