// Non-timed numerical smoke test. Check the actual GEMM, layout, metric and scale,
// not just the CPU pencil. Valid only for a nonsingular, untruncated small space.
extern "C" double shad_probe() {
    auto &s=*space;
    auto c=s.owner;
    if(s.staging || !s.k || s.n!=49152) return INFINITY;
    std::vector<F> u(s.count),d(s.count);
    std::vector<float> v(2*s.count);
    std::vector<double> x(2*s.count),scale(16);
    for(int i=0;i<16;i++) scale[i]=i?ldexp(1.,i*80-640):0.;
    stage_tail(c);
    gpu_ok(cudaMemcpyAsync(u.data(),s.u,s.count*sizeof(F),cudaMemcpyDeviceToHost,s.st));
    gpu_ok(cudaMemcpyAsync(d.data(),s.d,s.count*sizeof(F),cudaMemcpyDeviceToHost,s.st));
    gpu_ok(cudaMemcpyAsync(c->ws_sc,scale.data(),128,cudaMemcpyHostToDevice,s.st));
    gpu_ok(cudaMemsetAsync(c->ws_xe64,0,2*s.count*sizeof(double),s.st));
    gpu_ok(cudaStreamSynchronize(s.st));
    double worst=0;
    for(int phase=0;phase<=2;phase++){
        // P D = 0, R U = 0, Q D = U. Lane zero has an exactly zero source.
        auto &src=phase==2?u:d;
        for(int i=0;i<16*s.n;i++){
            int j=i%s.n*32+i/s.n;
            v[j]=i<s.n?0:src[i].x; v[j+16]=i<s.n?0:src[i].y;
        }
        gpu_ok(cudaMemcpyAsync(c->ws_pool,v.data(),2*s.count*sizeof(float),cudaMemcpyHostToDevice,s.st));
        project_shad(c->ws_pool,phase);
        gpu_ok(cudaMemcpyAsync(v.data(),c->ws_pool,2*s.count*sizeof(float),cudaMemcpyDeviceToHost,s.st));
        gpu_ok(cudaMemcpyAsync(x.data(),c->ws_xe64,2*s.count*sizeof(double),cudaMemcpyDeviceToHost,s.st));
        gpu_ok(cudaStreamSynchronize(s.st));
        for(int lane=0;lane<16;lane++){
            double norm=0,res=0,guess=0;
            for(int site=0;site<s.n;site++){
                int i=lane*s.n+site,j=site*32+lane;
                auto sq=[](double t){return t*t;};
                norm+=sq(src[i].x)+sq(src[i].y);
                res+=sq(v[j])+sq(v[j+16]);
                if(!lane && (x[j]!=0 || x[j+16]!=0 || v[j]!=0 || v[j+16]!=0)) return INFINITY;
                if(lane) guess+=sq(x[j]/scale[lane]-u[i].x)+sq(x[j+16]/scale[lane]-u[i].y);
            }
            if(!(norm>0) || !isfinite(norm+res+guess)) return INFINITY;
            worst=fmax(worst,sqrt(fmax(res/norm,guess)));
        }
    }
    return worst;
}
