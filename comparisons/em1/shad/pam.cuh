struct PamState {
    double rho[32],current[32],alpha[32],omega[32],beta[32],dot[32],norm[16];
    uint8_t active[16];
    int mv,any;
};
struct PamArgs {
    int n;
    const __half *links;
    const Clover16 *cl;
    const int *fw,*bw;
    const uint8_t *tw;
    __half *hx,*ht;
    float *sx,*st,*r,*r0,*p,*v,*s,*t,*dx;
    PamState *z;
    double tol;
    int limit;
};
#ifdef PAM_OS
#include "reduce.cuh"
#endif
#define PAM_FOR for (int i=tid;i<16*a.n;i+=blockDim.x*gridDim.x)
__device__ __forceinline__ void pam_poly(PamArgs a,float *x,float *out) {
    auto grid=cooperative_groups::this_grid();
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    PAM_FOR pam_pack_scaled_fp16_k<16>(i,a.n,16,x,a.hx,a.sx);
    grid.sync();
    #pragma unroll 1
    for(int k=0;k<12;k++) {
        PAM_FOR pam_hop_fused_mrhs_fp16_k<16>(i,a.n,1,0,a.links,a.cl,a.fw,a.bw,a.tw,
            a.hx,a.sx,nullptr,nullptr,a.ht,a.st,nullptr,nullptr,16);
        grid.sync();
        if(k==11) {
#ifdef PAM_OS
            return; // Finish the final hop within the reduction, one site/lane at a time.
#else
            PAM_FOR pam_hop_fused_mrhs_fp16_k<16>(i,a.n,0,2,a.links,a.cl,a.fw,a.bw,a.tw,
                a.ht,a.st,nullptr,nullptr,nullptr,nullptr,x,out,16);
#endif
        } else if(k&1) {
            PAM_FOR pam_hop_fused_mrhs_fp16_k<16>(i,a.n,0,0,a.links,a.cl,a.fw,a.bw,a.tw,
                a.ht,a.st,nullptr,nullptr,a.hx,a.sx,nullptr,nullptr,16);
        } else {
            PAM_FOR pam_hop_fused_mrhs_fp16_k<16,Clover16,true>(i,a.n,0,0,a.links,a.cl,a.fw,a.bw,a.tw,
                a.ht,a.st,nullptr,nullptr,a.hx,a.sx,nullptr,nullptr,16);
        }
        grid.sync();
    }
}
#include "pam_loop.cuh"
#undef PAM_FOR
static cudaError_t pam_launch(PamArgs &a,cudaStream_t stream,uint8_t *active,double *dot,int &mv) {
    int blocks=0,device=0;
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    gpu_ok(cudaGetDevice(&device));
    gpu_ok(cudaGetDeviceProperties(&prop,device));
    if(!prop.cooperativeLaunch) return cudaErrorNotSupported;
    gpu_ok(cudaFuncGetAttributes(&attr,pam_loop));
    gpu_ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,pam_loop,128,0));
    int grid=blocks*prop.multiProcessorCount;
    if(!blocks || a.n*16*24*sizeof(float)<sizeof(PamState)) return cudaErrorInvalidConfiguration;
    static thread_local bool reported=false;
    if(!reported) {
        fprintf(stderr,"PAM registers=%d local_bytes=%zu blocks_sm=%d occupancy=%.5f\n",
            attr.numRegs,attr.localSizeBytes,blocks,128.*blocks/prop.maxThreadsPerMultiProcessor);
        reported=true;
    }
    PamState h{};
    for(int i=0;i<16;i++){
        h.active[i]=active[i];
        h.rho[2*i]=h.alpha[2*i]=h.omega[2*i]=1;
    }
    memcpy(h.current,dot,32*sizeof(double));
    gpu_ok(cudaMemcpyAsync(a.z,&h,sizeof h,cudaMemcpyHostToDevice,stream));
    void *args[]={&a};
    gpu_ok(cudaLaunchCooperativeKernel((void*)pam_loop,grid,128,args,0,stream));
    gpu_ok(cudaMemcpyAsync(&h,a.z,sizeof h,cudaMemcpyDeviceToHost,stream));
    gpu_ok(cudaStreamSynchronize(stream));
    mv+=h.mv;
    return cudaSuccess;
}
