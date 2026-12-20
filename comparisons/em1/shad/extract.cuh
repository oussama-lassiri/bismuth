// Called only between batches. All solver buffers are idle, including b and x.
// Eight 16-vector FP32 snapshots occupy ws_pool. All other large slots are reused.
struct ShadBuild {
    Space &s=*space;
    DiracGpuCtx *c=s.owner;
    int n=s.n, threads=(s.count+255)/256, grid=(16*c->half_vol+127)/128;
    cudaStream_t st=s.st;
    double *x=c->ws_xe64,*tmp=c->ws_xo64,*sx=c->ws_r64,*other=c->ws_bt64;
    Z *a=(Z*)c->ws_be64,*b=(Z*)c->ws_bo64;
    Z one={1,0},zero={0,0};
    void load(int i,double *dest) {
        widen<<<2*threads,256,0,st>>>(c->ws_pool+2*s.count*i,dest,2*s.count);
    }
    void schur() {
        hop_fused_mrhs_k<double,Clover64,16><<<grid,128,0,st>>>(c->half_vol,1,0,c->d_links12_64,
            c->d_cl64_inv,c->d_fwd,c->d_bwd,c->d_twrap,x,nullptr,tmp,16);
        hop_fused_mrhs_k<double,Clover64,16><<<grid,128,0,st>>>(c->half_vol,0,1,c->d_links12_64,
            c->d_cl64,c->d_fwd,c->d_bwd,c->d_twrap,tmp,x,sx,16);
    }
    void clover(const Clover64 *cl,double *in,double *out) {
        apply_cl_inv_t_k<double,Clover64,16><<<grid,128,0,st>>>(c->half_vol,16,cl,in,out);
    }
    void gram(int j,int kind,Z *host) {
        if(kind==0) columns<<<threads,256,0,st>>>(x,b,n);
        if(kind==1) columns<true><<<threads,256,0,st>>>(sx,b,n);
        if(kind==2) {
            clover(c->d_cl64,x,tmp);
            columns<true><<<threads,256,0,st>>>(tmp,b,n);
        }
        for(int i=0;i<8;i++){
            load(i,other);
            columns<<<threads,256,0,st>>>(other,a,n);
            blas_ok(cublasZgemm(s.h,CUBLAS_OP_C,CUBLAS_OP_N,16,16,n,&one,a,n,b,n,
                                 &zero,s.temp,16));
            gpu_ok(cudaMemcpy2DAsync(host+kind*16384+16*i+j*2048,128*sizeof(Z),
                s.temp,16*sizeof(Z),16*sizeof(Z),16,cudaMemcpyDeviceToHost,st));
        }
    }
    void save(std::vector<F>& host,int offset) {
        gpu_ok(cudaMemcpyAsync(host.data()+size_t(offset)*n,s.staging,s.count*sizeof(F),
                               cudaMemcpyDeviceToHost,st));
    }
    void form(int offset,Z *coef) {
        for(int i=0;i<8;i++){
            load(i,other);
            columns<<<threads,256,0,st>>>(other,a,n);
            blas_ok(cublasZgemm(s.h,CUBLAS_OP_N,CUBLAS_OP_N,n,16,16,&one,a,n,
                coef+offset*128+i*16,128,i?&one:&zero,b,n));
        }
        narrow<<<threads,256,0,st>>>(b,s.staging?s.staging:s.u+size_t(offset)*n,s.count);
        if(s.staging) save(s.hu,offset);
        to_sites<<<threads,256,0,st>>>(b,x,n);
        schur();
        clover(c->d_cl64_inv,sx,tmp);
        columns<<<threads,256,0,st>>>(tmp,b,n);
        bool spill=compact && s.tail.size() && offset>=32;
        F *dst=s.staging?s.staging:spill?(F*)other:s.d+size_t(offset)*n;
        narrow<<<threads,256,0,st>>>(b,dst,s.count);
        if(s.staging) save(s.hd,offset);
        if(spill) gpu_ok(cudaMemcpyAsync(s.tail.data()+(offset-32)*size_t(n),dst,s.count*sizeof(F),cudaMemcpyDeviceToHost,st));
    }
};
extern "C" int shad_gram(Z *host) {
    auto &s=*space;
    s.harvest=false;
    if(s.blocks!=8) return s.blocks;
    gpu_ok(cudaMemcpyAsync(s.owner->ws_pool,s.snapshots.data(),s.snapshots.size()*sizeof(float),
                           cudaMemcpyHostToDevice,s.st));
    ShadBuild builder;
    for(int j=0;j<8;j++){
        builder.load(j,builder.x);
        builder.schur();
        for(int k=0;k<3;k++) builder.gram(j,k,host);
    }
    gpu_ok(cudaStreamSynchronize(s.st));
    return 8;
}
extern "C" int shad_install(int rank,const Z *coef,const F *inv) {
    auto &s=*space;
    if(s.k || s.harvest || s.blocks!=8 || (rank!=32 && rank!=64)) return -1;
    // The control solve or a prior candidate can have overwritten the snapshot scratch.
    gpu_ok(cudaMemcpyAsync(s.owner->ws_pool,s.snapshots.data(),s.snapshots.size()*sizeof(float),
                           cudaMemcpyHostToDevice,s.st));
    size_t bytes=size_t(rank)*s.n*sizeof(F);
    size_t available,total;
    gpu_ok(cudaMemGetInfo(&available,&total));
    if(available < 2*bytes-(compact && rank==64?2*s.count*sizeof(F):0)+(64ULL<<20)) {
        if(compact || available<s.count*sizeof(F)+(64ULL<<20)) return -1;
        s.hu.resize(size_t(rank)*s.n);
        s.hd.resize(size_t(rank)*s.n);
        gpu_ok(cudaMalloc(&s.staging,s.count*sizeof(F)));
    } else {
    gpu_ok(cudaMalloc(&s.u,bytes));
    gpu_ok(cudaMalloc(&s.d,compact && rank==64?bytes-2*s.count*sizeof(F):bytes));
    }
    fprintf(stderr,"STORAGE compact=%d streamed=%d basis_bytes=%zu\n",compact,!!s.staging,bytes);
    gpu_ok(cudaMalloc(&s.inv,(rank*rank+32*rank)*sizeof(F)));
    if(compact && rank==64) s.tail.resize(2*s.count);
    gpu_ok(cudaMemcpyAsync(s.temp,coef,rank*128*sizeof(Z),cudaMemcpyHostToDevice,s.st));
    gpu_ok(cudaMemcpyAsync(s.inv,inv,rank*rank*sizeof(F),cudaMemcpyHostToDevice,s.st));
    ShadBuild builder;
    for(int i=0;i<rank;i+=16) builder.form(i,s.temp);
    gpu_ok(cudaStreamSynchronize(s.st));
    s.k=rank;
    return 0;
}
