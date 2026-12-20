#include "small.hpp"
using F=cuComplex;
#include "storage.cuh"
static void good_blas(cublasStatus_t status){need(status==CUBLAS_STATUS_SUCCESS,"cuBLAS");}
template<bool pack> __global__ void columns272(float *native,F *col,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=16*n)return;
    int j=i%n*32+i/n;
    if(pack)col[i]=make_cuComplex(native[j],native[j+16]);
    else{native[j]=col[i].x; native[j+16]=col[i].y;}
}
// Double accumulation for small Gram matrices only; projection uses Cgemm.
__global__ void gram272(F *a,F *b,double2 *out,int n){
    int key=blockIdx.y,t=threadIdx.x;
    double x=0,y=0;
    for(int i=blockIdx.x*256+t;i<n;i+=gridDim.x*256){
        F u=a[i+n*(key%16)],v=b[i+n*(key/16)];
        x+=double(u.x)*v.x+double(u.y)*v.y;
        y+=double(u.x)*v.y-double(u.y)*v.x;
    }
    __shared__ double2 buf[256];
    buf[t]={x,y};
    for(int i=128;i;i/=2){
        __syncthreads();
        if(t<i){buf[t].x+=buf[t+i].x;buf[t].y+=buf[t+i].y;}
    }
    if(!t){atomicAdd(&out[key].x,buf[0].x);atomicAdd(&out[key].y,buf[0].y);}
}
__global__ void refine272(F *a,F *change,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n)a[i]=cuCaddf(a[i],change[i]);
}
struct Blocks {
    Mat projector;
    int kept=0;

    DiracGpuCtx *ctx;
    int n,count,grid;
    cudaStream_t st;
    cublasHandle_t handle{};
    F *c=nullptr,*small=nullptr,*w,*tmp,*v,*y;
    H *u=nullptr,*basis;
    double2 *acc=nullptr;
    explicit Blocks(DiracGpuCtx *p):ctx(p),n(p->half_vol*12),count(16*n),grid((count+255)/256),st(p->stream){
        need(p->ws_R==16,"wrong batch width");
        size_t free,total;gpu_ok(cudaMemGetInfo(&free,&total));
        need(free>size_t(count)*(32+storedBlocks*sizeof(H))+(64ull<<20),"insufficient device memory");
        good_blas(cublasCreate(&handle));good_blas(cublasSetStream(handle,st));
        good_blas(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH));
        gpu_ok(cudaMalloc(&c,size_t(count)*32));
        gpu_ok(cudaMalloc(&u,size_t(count)*storedBlocks*sizeof(H)));
        gpu_ok(cudaMalloc(&small,1024*sizeof(F)));
        gpu_ok(cudaMalloc(&acc,256*sizeof(double2)));
        // Outer residual has been scaled; restore odd guess before odd reconstruction.
        w=(F*)p->ws_r64;tmp=w+count;v=(F*)p->ws_xo64;y=v+count;
        basis=storedBlocks==14 ? u+4*count : (H*)(p->ws_pool+4*count);
    }
    ~Blocks(){cudaStreamSynchronize(st);cudaFree(c);cudaFree(u);cudaFree(small);cudaFree(acc);cublasDestroy(handle);}
    void load(H *x){scale272<false><<<grid,256,0,st>>>(x,v,count);}
    void save(H *x,F *src){scale272<true><<<grid,256,0,st>>>(x,src,count);}
    void sync(){gpu_ok(cudaStreamSynchronize(st));}
    Mat gram(F *a,F *b){
        gpu_ok(cudaMemsetAsync(acc,0,256*sizeof(double2),st));
        gram272<<<dim3(n>100000?128:8,256),256,0,st>>>(a,b,acc,n);
        Mat r(256);
        gpu_ok(cudaMemcpyAsync(r.data(),acc,4096,cudaMemcpyDeviceToHost,st));sync();
        return r;
    }
    void add(F *a,const Mat& b,F *out,bool clear=false){
        F host[256],one={1,0},zero={0,0};
        for(int i=0;i<256;i++)host[i]={float(b[i].real()),float(b[i].imag())};
        gpu_ok(cudaMemcpyAsync(small,host,sizeof host,cudaMemcpyHostToDevice,st));
        good_blas(cublasCgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,16,16,&one,a,n,small,16,clear?&zero:&one,out,n));
    }
    Mat remove(F *a,int k=16){
        F one={1,0},zero={0,0},neg={-1,0};
        good_blas(cublasCgemm(handle,CUBLAS_OP_C,CUBLAS_OP_N,k,16,n,&one,a,n,w,n,&zero,small,k));

        std::vector<F> host(k*16);
        gpu_ok(cudaMemcpyAsync(host.data(),small,host.size()*sizeof(F),cudaMemcpyDeviceToHost,st));sync();
        Mat r;for(F f:host)r.emplace_back(f.x,f.y);
        if(k==64 && kept<64){
            r=mul(projector,r,64,64,16);
            for(int i=0;i<1024;i++)host[i]={float(r[i].real()),float(r[i].imag())};
            gpu_ok(cudaMemcpyAsync(small,host.data(),host.size()*sizeof(F),cudaMemcpyHostToDevice,st));
        }
        good_blas(cublasCgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,16,k,&neg,a,n,small,k,&one,w,n));
        return r;
    }
    Mat qr(bool refine=false){
        Mat x,r; int rank=whiten(gram(w,w),x,r);

        add(w,x,tmp,true);
        std::swap(w,tmp);
        if(refine && rank){
            // Polar correction as a small additive update: don't round 1+epsilon to float.
            Mat d=gram(w,w);
            for(int j=0;j<256;j++)d[j]=0.5*(double(j%17==0 && j/17<rank)-d[j]);
            add(w,d,tmp,true);
            refine272<<<grid,256,0,st>>>(w,tmp,count);
            auto dr=mul(d,r,16,16,16);
            for(int j=0;j<256;j++)r[j]-=dr[j];
        }
        return r;
    }
};
