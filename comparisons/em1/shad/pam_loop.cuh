__device__ __forceinline__ void pam_div(const double *x,const double *y,double *o) {
    double d=y[0]*y[0]+y[1]*y[1];
    o[0]=d<1e-60?0:(x[0]*y[0]+x[1]*y[1])/d;
    o[1]=d<1e-60?0:(x[1]*y[0]-x[0]*y[1])/d;
}
__device__ __forceinline__ bool pam_valid(double *v){
    return isfinite(v[0]) && isfinite(v[1]) && hypot(v[0],v[1])>=1e-30;
}
__global__ void pam_loop(PamArgs a) {
    auto grid=cooperative_groups::this_grid();
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    PamState *z=a.z;
    // Every thread participates in every grid barrier, including inactive lanes.
    for(int num=0;num<a.limit;num+=2){
        if(tid==0) z->any=0;
        grid.sync();
        if(tid<16) {
            int j=2*tid;
            z->active[tid]&=pam_valid(z->current+j);
            if(z->active[tid]){
                double b[2],c[2];
                pam_div(z->current+j,z->rho+j,b);
                pam_div(z->alpha+j,z->omega+j,c);
                z->beta[j]=b[0]*c[0]-b[1]*c[1];
                z->beta[j+1]=b[0]*c[1]+b[1]*c[0];
                atomicExch(&z->any,1);
            }
            z->dot[j]=z->dot[j+1]=z->norm[tid]=0;
        }
        grid.sync();
        if(!z->any) return;
        PAM_FOR pam_bicg_p_upd_fast_k<16>(i,a.n,16,a.r,a.v,a.p,z->omega,z->beta,z->active);
        grid.sync();
        pam_poly(a,a.p,a.v);
#ifdef PAM_OS
        pam_dot_coal_mrhs_k<16>(a,a.p,a.v,a.n,16,a.r0,a.v,z->dot,nullptr);
#else
        pam_dot_coal_mrhs_k<16>(a.n,16,a.r0,a.v,z->dot,nullptr);
#endif
        grid.sync();
        if(tid<16){
            int j=2*tid;
            z->active[tid]&=pam_valid(z->dot+j);
            if(z->active[tid]) pam_div(z->current+j,z->dot+j,z->alpha+j);
            else z->alpha[j]=z->alpha[j+1]=0;
            z->dot[j]=z->dot[j+1]=0;
        }
        grid.sync();
        PAM_FOR pam_bicg_s_upd_fast_k<16>(i,a.n,16,a.r,a.v,a.s,z->alpha);
        grid.sync();
        pam_poly(a,a.s,a.t);
#ifdef PAM_OS
        pam_dot_coal_mrhs_k<16>(a,a.s,a.t,a.n,16,a.t,a.s,z->dot,z->norm);
#else
        pam_dot_coal_mrhs_k<16>(a.n,16,a.t,a.s,z->dot,z->norm);
#endif
        grid.sync();
        if(tid<16){
            int j=2*tid;
            for(int q=j;q<j+2;q++){
                z->omega[q]=z->active[tid] && z->norm[tid]>=1e-30 ?
                            z->dot[q]/z->norm[tid]:0.;
                z->rho[q]=z->current[q];
                z->current[q]=0;
            }
            z->norm[tid]=0;
        }
        grid.sync();
        pam_bicg_xr_norm_rho_k<16>(a.n,16,a.r0,a.p,a.s,a.t,a.dx,a.r,z->alpha,z->omega,
                                  z->active,z->current,z->norm);
        grid.sync();
        if(tid<16) z->active[tid]&=isfinite(z->norm[tid]) && sqrt(z->norm[tid])>a.tol &&
                                   pam_valid(z->omega+2*tid);
        if(tid==0) z->mv=num+2;
        grid.sync();
    }
}
