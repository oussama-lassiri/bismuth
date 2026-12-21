// Private to one correction; never expose this interleaved layout to the outer solve.
// Scratch is cudaMalloc-aligned, 12 half2 values per lane, 16 lanes per site.
__device__ __forceinline__ void duet_store(int tid, const float x[24], __half2 *p, float *sc) {
    float mx = 0;
    #pragma unroll
    for (int k=0;k<24;k++) mx=fmaxf(mx,fabsf(x[k]));
    float inv = mx>1.e-30f ? 32768.f/mx : 0.f;
    sc[tid] = mx>1.e-30f ? mx*(1.f/32768.f) : 1.f;
    #pragma unroll
    for (int k=0;k<12;k++) p[k*16]=__floats2half2_rn(x[2*k]*inv,x[2*k+1]*inv);
}
__global__ void duet_pack(int sites, const float *x, __half2 *p, float *sc) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x, s=tid/16, r=tid%16;
    if (s>=sites) return;
    float a[24];
    #pragma unroll
    for (int k=0;k<24;k++) a[k]=x[(24*s+k)*16+r];
    duet_store(tid,a,p+192*s+r,sc);
}
__device__ __forceinline__ void duet_load(const __half2 *p, float x[24]) {
    #pragma unroll
    for (int k=0;k<12;k++) {
        float2 t=__half22float2(__ldg(p+k*16));
        x[2*k]=t.x;
        x[2*k+1]=t.y;
    }
}
// The shifted even update reads its own old site, not a neighbour or another lane.
template<int parity, bool add=false>
__global__ void duet_hop(int sites, const __half *__restrict__ links,
        const Clover16 *__restrict__ cl, const int *__restrict__ fwd,
        const int *__restrict__ bwd, const uint8_t *__restrict__ wraps,
        const __half2 *__restrict__ x, const float *__restrict__ xs,
        __half2 *__restrict__ y, float *__restrict__ ys, float *sum, float a) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x, s=tid/16, r=tid%16;
    if (s>=sites) return;
    int id=parity*sites+s;
    uint8_t w=wraps[id];
    float acc[24]={}, out[24];
    #pragma unroll
    for(int mu=0;mu<4;mu++) {
        int f=fwd[4*id+mu], b=bwd[4*id+mu];
        float sf=((w&4)||(mu==0&&(w&8))?0.f:(mu==0&&(w&1)?.5f:-.5f))*xs[f*16+r];
        float sb=((w&4)||(mu==0&&(w&16))?0.f:(mu==0&&(w&2)?.5f:-.5f))*xs[b*16+r];
        float u[18], spin[24];
        unpack12_h(links+(id*4+mu)*12,false,sf,u);
        duet_load(x+192*f+r,spin);
        apply_hop_reg(spin,acc,u,mu,false);
        unpack12_h(links+(((1-parity)*sites+b)*4+mu)*12,true,sb,u);
        duet_load(x+192*b+r,spin);
        apply_hop_reg(spin,acc,u,mu,true);
    }
    apply_clover_reg(cl+id,acc,out);
    __half2 *p=y+192*s+r;
    if constexpr(add) {
        float scale=ys[tid];
        #pragma unroll
        for(int k=0;k<12;k++){
            float2 v=__half22float2(p[16*k]);
            #pragma unroll
            for(int j=0;j<2;j++){
                int i=2*k+j;
                float z=(j?v.y:v.x)*scale;
                out[i]=a*out[i]-(a-1.f)*z;
                sum[(24*s+i)*16+r]+=a*z+out[i];
            }
        }
    }
    duet_store(tid,out,p,ys);
}
