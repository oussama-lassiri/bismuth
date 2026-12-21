if (replaying) {
    auto &plan = ctx->plan;
    const auto &weights = plan.weights;
    // Four groups for a short polynomial, five or more for a long one.
    // Avoid oversolving the last group: the FP64 defect decides when to stop.
    int n = int(weights.size());
    int groups = n < 80 ? 4 : 5;
    int span = std::min(80, std::max(8, (n + groups - 1) / groups));
    int need = std::max(4, int(ceil(n * log(max_rel / (0.4 * tol)) / 24.0)) + 2);
    int count = std::min({n - cursor, span, need});
    if (count <= 0 || count > max_iters - matvecs) {
        rc = 1;
        goto cleanup;
    }
    auto get = [&](int i) {
        auto z = weights[cursor + i];
        return make_float2(float(z.real()), float(z.imag()));
    };
    auto x = reinterpret_cast<__half2 *>(d_hx), t = reinterpret_cast<__half2 *>(d_ht);
    replay_start<<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, d_r, x, d_sx, get(0),
                                                  count == 1 ? d_dx : nullptr);
    for (int j = 1; j < count; ++j) {
        duet_hop<1><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, ctx->d_links12_h,
                                                     ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd,
                                                     ctx->d_twrap, x, d_sx, t, d_st, nullptr, 0);
        auto even = [&](auto final_step) {
            replay_even<decltype(final_step)::value><<<grd_op, blk, 0, ctx->stream>>>(
                ctx->half_vol, ctx->d_links12_h, ctx->d_cl_inv_h, ctx->d_fwd, ctx->d_bwd,
                ctx->d_twrap, t, d_st, x, d_sx, d_r, d_dx, get(j));
        };
        if (j + 1 == count)
            even(std::true_type{});
        else
            even(std::false_type{});
    }
    cursor += count;
    if (cursor == int(weights.size()))
        cursor = 0;
    plan.shifts += count;
    // Number of FP32 K calls; one FP64 Schur refresh replaces the final K.
    matvecs += count - 1;
    f32_accum_to_f64_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, 0, d_dx, d_sc, d_xe64);
    CK_CLEAN(cudaGetLastError());
    updated = true;
    continue;
}
