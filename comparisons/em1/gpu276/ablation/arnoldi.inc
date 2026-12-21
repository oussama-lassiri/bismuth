// One separately labelled GMRES/LapH0 arm. No restarts or silent switch to BiCGStab.
if (ctx->plan.gmres) {
    constexpr int limit=384, ld=limit+1;
    const int m=h*12, grid=(m+255)/256;
    const size_t bytes=size_t(m)*limit*sizeof(double2);
    size_t available,total;
    gpu_ok(cudaMemGetInfo(&available,&total));
    if (available < bytes + (256u<<20)) {
        fprintf(stderr,"GMRES requires %zu bytes for Q, free=%zu\n",bytes,available);
        return false;
    }
    Arnoldi workspace;
    gpu_ok(cudaMalloc(&workspace.q,bytes));
    blas_ok(cublasCreate(&workspace.handle));
    blas_ok(cublasSetStream(workspace.handle,st));
    auto handle=workspace.handle;
    auto Q=workspace.q;
    // r and u are idle until the explicit residual check.
    auto w=reinterpret_cast<double2*>(r), c=reinterpret_cast<double2*>(u);
    const double2 one={1,0},neg={-1,0},zero={0,0};
    List H(ld*limit), coeff;
    std::vector<double2> column(limit);
    gm_layout<true><<<grid,256,0,st>>>(h,b,Q,1./sqrt(n2));
    for (int k=1;k<=limit;++k) {
        gm_layout<false><<<grid,256,0,st>>>(h,p,Q+size_t(k-1)*m,1.);
        apply(p,v);
        gm_layout<true><<<grid,256,0,st>>>(h,v,w,1.);
        auto col=&H[(k-1)*ld];
        for (int pass=0;pass<2;++pass) {
            blas_ok(cublasZgemv(handle,CUBLAS_OP_C,m,k,&one,Q,m,w,1,&zero,c,1));
            blas_ok(cublasZgemv(handle,CUBLAS_OP_N,m,k,&neg,Q,m,c,1,&one,w,1));
            gpu_ok(cudaMemcpyAsync(column.data(),c,k*sizeof(double2),cudaMemcpyDeviceToHost,st));
            gpu_ok(cudaStreamSynchronize(st));
            for (int i=0;i<k;++i) col[i]+=Z(column[i].x,column[i].y);
        }
        double norm=0;
        blas_ok(cublasDznrm2(handle,m,w,1,&norm));
        if (!(norm>=0 && std::isfinite(norm))) return false;
        col[k]=norm;
        ctx->plan.iterations=k;
        // Test in pairs to reduce host QR overhead. The true teacher residual,
        // not an Arnoldi estimate, is the admission criterion.
        if ((k%2==0 || norm<1e-14) && harmonic(H,ld,k,coeff,ctx->plan.weights)) {
            for (int i=0;i<k;++i) column[i]={coeff[i].real(),coeff[i].imag()};
            gpu_ok(cudaMemcpyAsync(c,column.data(),k*sizeof(double2),cudaMemcpyHostToDevice,st));
            blas_ok(cublasZgemv(handle,CUBLAS_OP_N,m,k,&one,Q,m,c,1,&zero,w,1));
            gm_layout<false><<<grid,256,0,st>>>(h,x,w,sqrt(n2));
            apply(x,u);
            update(u,b,u,-1.);
            ctx->plan.residual=sqrt(dot(u,u).real()/n2);
            return ctx->plan.residual<=3.1e-11;
        }
        if (norm<1e-14) return false;
        if (k<limit) {
            double inv=1./norm;
            blas_ok(cublasZdscal(handle,m,&inv,w,1));
            gpu_ok(cudaMemcpyAsync(Q+size_t(k)*m,w,m*sizeof(double2),cudaMemcpyDeviceToDevice,st));
        }
    }
    return false;
}
