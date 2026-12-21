// M = gamma5 Aee. Input is already multiplied by Aee^-1 by Pair12.
__global__ void metric(const float *x,const Metric *cl,F *out,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int site=i/16, lane=i%16;
    if (site>=n/12) return;
    Real a[24],b[24];
    #pragma unroll
    for (int j=0;j<24;j++) a[j]=x[site*384+j*16+lane];
    apply_clover_reg(cl+site,a,b);
    #pragma unroll
    for (int j=0;j<12;j++){
        float sign=j<6?1.f:-1.f;
        out[lane*n+site*12+j]=shad_complex(sign*b[2*j],sign*b[2*j+1]);
    }
}
__global__ void lift(F *col,int n,float *v,double *x,const double *scale) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=16*n) return;
    int j=native_index(i,n);
    if(x){
        double t=scale[i/n];
        x[j]+=t*col[i].x; x[j+16]+=t*col[i].y;
    } else {
        v[j]-=col[i].x; v[j+16]-=col[i].y;
    }
}
// The odd guess is recomputed before reconstruction. Use the whole odd
// buffer for the last 32 columns of AU; ws_r64 is idle after the scaled conversion.
static void stage_tail(DiracGpuCtx *ctx) {
    auto &s=*space;
    if(ctx!=s.owner) throw std::runtime_error("wrong space");
    if (compact && s.k==64) {
        s.mark();
        gpu_ok(cudaMemcpyAsync((F*)ctx->ws_xo64,s.tail.data(),2*s.count*sizeof(F),
                               cudaMemcpyHostToDevice,s.st));
        s.mark();
    }
}
// phase 0: lift coarse guess + left residual. 1: P A p(A). 2: (I-Q A) correction.
static void project_shad(float *v,int phase) {
    if(!space || !space->k) return;
    auto &s=*space;
    auto c=s.owner;
    int k=s.k,n=s.n,last=compact && k==64?32:0,top=k-last,grid=(s.count+255)/256;
    F *w=(F*)c->ws_r64,*tail=(F*)c->ws_xo64,*alpha=s.inv+k*k,*sol=alpha+16*k;
    const F one={1,0},zero={0,0};
    s.mark();
    ++s.calls;
#ifdef SHAD_FP64
    auto cl=c->d_cl64;
#else
    auto cl=c->d_cl;
#endif
    metric<<<(16*c->half_vol+127)/128,128,0,s.st>>>(v,cl,w,n);
    auto dot=[&](F *matrix,int cols,int offset) {
        blas_ok(shad_gemm(s.h,CUBLAS_OP_C,CUBLAS_OP_N,cols,16,n,&one,matrix,n,w,n,
                             &zero,alpha+offset,k));
    };
    auto stream=[&](auto &host,auto operation) {
        for(int i=0;i<k;i+=16){
            gpu_ok(cudaMemcpyAsync(s.staging,host.data()+size_t(i)*n,s.count*sizeof(F),
                                   cudaMemcpyHostToDevice,s.st));
            operation(s.staging,16,i);
        }
    };
    if(s.staging) stream(phase==2?s.hd:s.hu,dot);
    else if(phase==2){
        dot(s.d,top,0);
        if(last) dot(tail,last,top);
    }else dot(s.u,k,0);
    blas_ok(shad_gemm(s.h,CUBLAS_OP_N,CUBLAS_OP_N,k,16,k,&one,s.inv,k,alpha,k,&zero,sol,k));
    auto add=[&](F *matrix,int cols,int offset) {
        blas_ok(shad_gemm(s.h,CUBLAS_OP_N,CUBLAS_OP_N,n,16,cols,&one,matrix,n,sol+offset,k,
                             offset?&one:&zero,w,n));
    };
    if(phase==0){
        if(s.staging) stream(s.hu,add); else add(s.u,k,0);
        lift<<<grid,256,0,s.st>>>(w,n,nullptr,c->ws_xe64,c->ws_sc);
    }
    if(s.staging) stream(phase==2?s.hu:s.hd,add);
    else if(phase==2) add(s.u,k,0);
    else {
        add(s.d,top,0);
        if(last) add(tail,last,top);
    }
    lift<<<grid,256,0,s.st>>>(w,n,v,nullptr,nullptr);
    gpu_ok(cudaGetLastError());
    s.mark();
}
