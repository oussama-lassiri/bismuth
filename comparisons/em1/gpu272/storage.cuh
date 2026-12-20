// Both formats use FP32 C; only storage of V and U changes.
#ifdef GCRO_FP32
using H=F;
template<bool pack> __global__ void scale272(H *saved,F *high,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count){
        if(pack)saved[i]=high[i];
        else high[i]=saved[i];
    }
}
#else
using H=__half2;
template<bool pack> __global__ void scale272(H *low,F *high,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    if(pack)low[i]=__floats2half2_rn(high[i].x*4096,high[i].y*4096);
    else{float2 z=__half22float2(low[i]);high[i]=make_cuComplex(z.x/4096,z.y/4096);}
}
#endif
// For 16-bit V, the old BiCGStab slots hold all ten blocks.
// Otherwise allocate V immediately after U; cudaFree(u) releases both.
constexpr size_t storedBlocks=sizeof(H)==4 ? 4 : 14;
