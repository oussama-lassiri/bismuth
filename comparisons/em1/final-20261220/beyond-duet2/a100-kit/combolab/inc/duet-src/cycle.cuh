// Private dispatch tags: 6 Charm, 12 Light, 10 Em1 (new here). None is a polynomial degree.
if (cur_prec == 4 && R == 16 && (poly_length == 12 || poly_length == 6 || poly_length == 10)) {
    const bool light = poly_length == 12, em1 = poly_length == 10;
    float a=em1?2.3f:light?2.625f:1.9f;
    int cap=em1?22:light?44:8;
    double rate=em1?.31:light?.14:.95;
#ifdef DUET_PILOT
    if (getenv("DUET_A")) a=atof(getenv("DUET_A"));
    if (getenv("DUET_CAP")) cap=atoi(getenv("DUET_CAP"));
#endif
    double debt=log(max_rel/(0.4*tol));
    int pairs=std::min(cap,int(ceil(debt/rate))+(light?6:1));
    int hops=2*pairs-1;
    if (pairs<1 || hops>max_iters-matvecs) break;
#ifdef DUET_PILOT
    fprintf(stderr,"DUET cycle=%d worst=%.12g a=%.6g pairs=%d\n",restarts,max_rel,a,pairs);
#endif
    auto x=reinterpret_cast<__half2*>(d_hx), t=reinterpret_cast<__half2*>(d_ht);
    CK_CLEAN(cudaMemsetAsync(d_dx,0,nf*sizeof(float),ctx->stream));
    duet_pack<<<grd_op,blk,0,ctx->stream>>>(ctx->half_vol,d_r,x,d_sx);
    for(int step=0;step<hops;step++) {
        duet_hop<1><<<grd_op,blk,0,ctx->stream>>>(ctx->half_vol,ctx->d_links12_h,
            ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,ctx->d_twrap,x,d_sx,t,d_st,nullptr,a);
        if(step&1)
            duet_hop<0><<<grd_op,blk,0,ctx->stream>>>(ctx->half_vol,ctx->d_links12_h,
                ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,ctx->d_twrap,t,d_st,x,d_sx,nullptr,a);
        else
            duet_hop<0,true><<<grd_op,blk,0,ctx->stream>>>(ctx->half_vol,ctx->d_links12_h,
                ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,ctx->d_twrap,t,d_st,x,d_sx,d_dx,a);
    }
    matvecs+=hops;
    f32_accum_to_f64_k<<<grd_vec24,256,0,ctx->stream>>>(ctx->half_vol,R,0,d_dx,d_sc,d_xe64);
    CK_CLEAN(cudaGetLastError());
    updated=true;
    continue;
}
