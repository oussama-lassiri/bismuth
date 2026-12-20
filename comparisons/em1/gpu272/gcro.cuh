#include "blocks.cuh"
struct Recycle:Blocks {
    using Blocks::Blocks;
    using Clock=std::chrono::steady_clock;
    bool enabled=false,learned=false,ready=false;
    Mat inv;
    double core=0,orth=0,setup=0,refresh=0;
    int calls=0;
    double stop(Clock::time_point t){sync();return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
    template<class Apply> void op(Apply& apply){
        float *a=ctx->ws_pool,*b=a+2*count;
        columns272<false><<<grid,256,0,st>>>(a,v,n);
        apply(a,b);
        columns272<true><<<grid,256,0,st>>>(b,w,n);
    }
    template<class Apply> void rebuild(Apply& apply){
        auto start=Clock::now();
        Mat r(4096),eye(4096);
        for(int i=0;i<64;i++)eye[i*65]=1.;
        for(int j=0;j<4;j++){
            load(u+j*count);op(apply);
            for(int t=0;t<2;t++)for(int i=0;i<j;i++)
                {Mat h=gram(c+i*count,w);put(r,64,i*16,j*16,h);for(auto& z:h)z=-z;add(c+i*count,h,w);}
            put(r,64,j*16,j*16,qr(true));
            gpu_ok(cudaMemcpyAsync(c+j*count,w,count*sizeof(F),cudaMemcpyDeviceToDevice,st));
        }
        // Keep U compressed and apply R^-1 to small coefficients, not to the stored U.
        inv=lsq(r,eye,64,64,64,1e-6,&kept);
        projector=mul(r,inv,64,64,64);
        Mat metric(4096);
        // R R+ is the retained left singular space. Check the effective C only.
        for(int j=0;j<4;j++)for(int i=0;i<4;i++){
            Mat g=gram(c+i*count,c+j*count);
            put(metric,64,i*16,j*16,g);
        }
        auto projected=mul(projector,mul(metric,projector,64,64,64),64,64,64);
        double defect=0;
        for(int i=0;i<4096;i++)defect+=std::norm(projected[i]-projector[i]);
        fprintf(stderr,"REFRESH C_frobenius=%.9g\n",sqrt(defect));
        need(defect<1e-12,"C orthogonality");
        ready=true;refresh+=stop(start);
    }
    template<class Apply> int cycle(Apply& apply,float *rhs,float *dx,double tol){
        // Save the RHS before reusing its slot for packed Arnoldi vectors.
        columns272<true><<<grid,256,0,st>>>(rhs,y,n);
        if(learned&&!ready&&!calls)rebuild(apply);
        auto start=Clock::now();
        gpu_ok(cudaMemcpyAsync(w,y,count*sizeof(F),cudaMemcpyDeviceToDevice,st));
        Mat h(176*160),b(176*16),coupling(64*160),alpha;
        if(ready)alpha=remove(c,64);
        put(b,176,0,0,qr());
        int steps=10;
        Mat z;
        for(int j=0;j<10;j++){
            save(basis+j*count,w);
            load(basis+j*count);
            orth+=stop(start);
            start=Clock::now();op(apply);core+=stop(start);
            start=Clock::now();
            for(int pass=0;pass<2;pass++){
                if(ready)put(coupling,64,0,j*16,remove(c,64),64);
                for(int i=0;i<=j;i++){
                    load(basis+i*count);
                    put(h,176,16*i,16*j,remove(v));
                }
            }
            put(h,176,16*(j+1),16*j,qr());
            if(calls && j==5){
                // Can the second correction already meet the 16-application budget?
                auto p=part(h,176,0,0,112,96),q=part(b,176,0,0,112,16);
                auto trial=lsq(p,q,112,96,16,1e-7,nullptr);
                auto fit=mul(p,trial,112,96,16);
                bool ok=true;
                for(int l=0;l<16;l++){
                    double ss=0;
                    for(int i=112*l;i<112*(l+1);i++)ss+=std::norm(fit[i]-q[i]);
                    if(!(sqrt(ss)<=tol))ok=false;
                }
                if(ok){steps=6;z.resize(160*16);put(z,160,0,0,trial,96);break;}
            }
        }
        if(z.empty())z=lsq(h,b,176,160,16,1e-7,nullptr);
        for(int i=0;i<steps;i++){
            load(basis+i*count);add(v,part(z,160,16*i,0),y,i==0);
        }
        if(ready){
            auto bz=mul(coupling,z,64,160,16);
            for(int i=0;i<1024;i++)alpha[i]-=bz[i];
            auto correction=mul(inv,alpha,64,64,16);
            for(int i=0;i<4;i++){load(u+i*count);add(v,part(correction,64,16*i,0),y);}
        }
        orth+=stop(start);
        if(!learned){
            start=Clock::now();
            Mat g=harmonic(h);
            for(int j=0;j<4;j++){
                for(int i=0;i<10;i++){
                    load(basis+i*count);add(v,part(g,160,i*16,j*16),w,i==0);
                }
                save(u+j*count,w);
            }
            learned=true;setup+=stop(start);
        }
        columns272<false><<<grid,256,0,st>>>(dx,y,n);
        calls++;return steps;
    }
};
static thread_local Recycle *gc=nullptr;
extern "C" void gc_start(DiracGpuCtx *ctx){need(!gc,"already started");gc=new Recycle(ctx);}
extern "C" void gc_stop(){delete gc;gc=nullptr;}
extern "C" void gc_on(bool on){
    gc->enabled=on;
    gc->core=gc->orth=gc->setup=gc->refresh=0;
    gc->calls=0;
}
extern "C" void gc_report(){
    fprintf(stderr,"GCRO cycles=%d active_k_modes=%d core_ms=%.6f gemm_proj_ms=%.6f ritz_setup_ms=%.6f c_refresh_ms=%.6f\n",
            gc->calls,gc->ready?gc->kept:0,gc->core,gc->orth,gc->setup,gc->refresh);
}
