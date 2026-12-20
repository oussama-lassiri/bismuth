// Private Pair12 extension: one thread, one context, one field. Zero production ABI changes.
#include <vector>
#include <stdexcept>
using Z = cuDoubleComplex;
#ifdef SHAD_FP64
using F = cuDoubleComplex;
using Metric = Clover64;
using Real = double;
constexpr bool compact = false;
#define shad_gemm cublasZgemm
#define shad_complex make_cuDoubleComplex
#else
using F = cuComplex;
using Metric = Clover32;
using Real = float;
constexpr bool compact = true;
#define shad_gemm cublasCgemm
#define shad_complex make_cuComplex
#endif
static void blas_ok(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("SHAD cuBLAS failed");
}
struct Space {
    DiracGpuCtx *owner = nullptr;
    cublasHandle_t h = nullptr;
    cudaStream_t st = nullptr;
    int n = 0, k = 0, blocks = 0, calls = 0;
    bool harvest = false;
    size_t count = 0;
    std::vector<float> snapshots;
    std::vector<F> tail;
    // Verification-only streaming for full FP64 on devices with insufficient memory.
    F *staging=nullptr;
    std::vector<F> hu,hd;
    F *u = nullptr, *d = nullptr, *inv = nullptr;
    Z *temp = nullptr;
    std::vector<cudaEvent_t> events;
    void mark() {
        cudaEvent_t ev;
        gpu_ok(cudaEventCreate(&ev));
        events.push_back(ev);
        gpu_ok(cudaEventRecord(ev,st));
    }
    double timing() {
        gpu_ok(cudaStreamSynchronize(st));
        double total=0;
        for (size_t i=1;i<events.size();i+=2) {
            float t;
            gpu_ok(cudaEventElapsedTime(&t,events[i-1],events[i]));
            total+=t;
        }
        for (auto ev:events) gpu_ok(cudaEventDestroy(ev));
        events.clear();
        return total;
    }
    void capture(float *p, int mv) {
        if (!harvest || blocks>=8 || mv%4!=2) return;
        gpu_ok(cudaMemcpyAsync(snapshots.data()+2*count*blocks++,p,count*2*sizeof(float),
                               cudaMemcpyDeviceToHost,st));
    }
    void close() {
        timing();
        gpu_ok(cudaFree(staging));
        gpu_ok(cudaFree(u)); gpu_ok(cudaFree(d)); gpu_ok(cudaFree(inv)); gpu_ok(cudaFree(temp));
        if (h) blas_ok(cublasDestroy(h));
    }
};
static thread_local Space *space=nullptr;
extern "C" int shad_begin(DiracGpuCtx *ctx) {
    if (!ctx || space || ctx->ws_R!=16) return -1;
    space=new Space{};
    auto &s=*space;
    s.owner=ctx; s.st=ctx->stream; s.n=ctx->half_vol*12; s.count=size_t(s.n)*16;
    s.snapshots.resize(s.count*16);
    s.harvest=true;
    blas_ok(cublasCreate(&s.h));
    blas_ok(cublasSetStream(s.h,s.st));
    gpu_ok(cudaMalloc(&s.temp,128*128*sizeof(Z)));
    return 0;
}
extern "C" void shad_end() {
    if(space){space->close();delete space;space=nullptr;}
}
extern "C" double shad_time(int *calls) {
    *calls=space->calls;
    space->calls=0;
    return space->timing();
}
__device__ static int native_index(int i,int n) {
    return (i%n)*32+i/n;
}
template<bool gamma=false>
__global__ void columns(const double *x,Z *out,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=16*n) return;
    int j=native_index(i,n);
    double sign=gamma && (i%n)%12>=6 ? -1. : 1.;
    out[i]=make_cuDoubleComplex(sign*x[j],sign*x[j+16]);
}
__global__ void to_sites(const Z *x,double *y,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=16*n) return;
    int j=native_index(i,n);
    y[j]=x[i].x; y[j+16]=x[i].y;
}
__global__ void widen(const float *x,double *y,int size) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<size) y[i]=x[i];
}
__global__ void narrow(const Z *x,F *y,int size){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<size) y[i]=shad_complex(x[i].x,x[i].y);
}
