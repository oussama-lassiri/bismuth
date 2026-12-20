    // K(y) is now in registers. The same thread owns the old y and its scale.
    float scale=ys[tid];
    #pragma unroll
    for(int k=0;k<12;++k) {
        int i=(24*s+2*k)*16+r;
        float2 old=__half22float2(p[16*k]);
        float re=old.x*scale,im=old.y*scale;
        float dr=rhs[i]+out[2*k]-re, di=rhs[i+16]+out[2*k+1]-im;
        out[2*k]=re+weight.x*dr-weight.y*di;
        out[2*k+1]=im+weight.y*dr+weight.x*di;
        if constexpr(last) { dx[i]=out[2*k]; dx[i+16]=out[2*k+1]; }
    }
    if constexpr(!last) duet_store(tid,out,p,ys);
}
__global__ void replay_start(int sites,const float *rhs,__half2 *p,float *sc,float2 w,float *last) {
    int t=blockIdx.x*blockDim.x+threadIdx.x,s=t/16,r=t%16;
    if(s>=sites) return;
    float a[24];
    #pragma unroll
    for(int j=0;j<12;++j) {
        int i=(24*s+2*j)*16+r;
        a[2*j]=w.x*rhs[i]-w.y*rhs[i+16];
        a[2*j+1]=w.y*rhs[i]+w.x*rhs[i+16];
        if(last){ last[i]=a[2*j]; last[i+16]=a[2*j+1]; }
    }
    if(!last) duet_store(t,a,p+192*s+r,sc);
}
