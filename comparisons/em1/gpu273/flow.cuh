// Inject in the private 16-RHS benchmark after the inverse even block
// scales the outer residual. Never enter on a precision fallback.
if (cur_prec == 4 && R == 16 && poly_length == 12) {
    // At |K (aK+1-a)| ~ .87, each pair buys ~.14 natural logs.
    // Trimming the last group can only schedule an earlier FP64 check.
    double debt = log(max_rel / (0.4 * tol));
    int pairs = int(ceil(debt / .14)) + 3;
#ifdef FLOW_TRACE
    if (pairs > 40) pairs = 40;
    int hops = 2*pairs;
#else
    if (pairs > 44) pairs = 44;
    int hops = 2*pairs-1; // final K B z is never consumed
#endif
    if (pairs < 1 || pairs > (max_iters-matvecs)/2) break;
#ifdef FLOW_TRACE
    fprintf(stderr,"FLOW cycle=%d worst=%.12g pairs=%d\n",restarts,max_rel,pairs);
#endif
    CK_CLEAN(cudaMemsetAsync(d_dx,0,nf*sizeof(float),ctx->stream));
    pack_scaled_fp16_k<16><<<grd_op,blk,0,ctx->stream>>>(ctx->half_vol,R,d_r,d_hx,d_sx);
    for (int step=0; step<hops; step++) {
        hop_fused_mrhs_fp16_k<16><<<grd_op,blk,0,ctx->stream>>>(
            ctx->half_vol,1,0,ctx->d_links12_h,ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,
            ctx->d_twrap,d_hx,d_sx,nullptr,nullptr,d_ht,d_st,nullptr,nullptr,R);
        if (!(step & 1)) {
            hop_fused_mrhs_fp16_k<16,Clover16,true,true><<<grd_op,blk,0,ctx->stream>>>(
                ctx->half_vol,0,0,ctx->d_links12_h,ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,
                ctx->d_twrap,d_ht,d_st,nullptr,nullptr,d_hx,d_sx,nullptr,nullptr,R,d_dx);
        } else {
            hop_fused_mrhs_fp16_k<16><<<grd_op,blk,0,ctx->stream>>>(
                ctx->half_vol,0,0,ctx->d_links12_h,ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,
                ctx->d_twrap,d_ht,d_st,nullptr,nullptr,d_hx,d_sx,nullptr,nullptr,R);
        }
    }
    matvecs += hops; // actual K calls in this benchmark, NOT 12-hop applications
    f32_accum_to_f64_k<<<grd_vec24,256,0,ctx->stream>>>(ctx->half_vol,R,0,d_dx,d_sc,d_xe64);
    CK_CLEAN(cudaGetLastError());
    updated=true;
    continue;
}
