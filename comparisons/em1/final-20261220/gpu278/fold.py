"""Private 16-source specialization. Abort generation on unknown source text."""


def install(edit):
    edit(
        "    auto run = [&](auto tag) { constexpr int RT = decltype(tag)::value; f64_maxabs_k",
        """    if (fold && a1) {
        pack_max<<<dim3(1024, 2), dim3(32, 8), 0, st>>>(
            (double*)ctx->ws_pool, a0, a1, hv * 24, ctx->ws_n2);
    } else {
    auto run = [&](auto tag) { constexpr int RT = decltype(tag)::value; f64_maxabs_k""",
    )
    edit(
        "    if (cudaGetLastError() || cudaMemcpyAsync(h_mx,",
        "    }\n    if (cudaGetLastError() || cudaMemcpyAsync(h_mx,",
    )
    edit(
        "int R_TILE>\n__global__ void hop_fused_mrhs_k",
        "int R_TILE, bool emit = false>\n__global__ void hop_fused_mrhs_k",
    )
    edit(
        "const T *__restrict__ x_diag, T *__restrict__ y_out, int R\n) {",
        "const T *__restrict__ x_diag, T *__restrict__ y_out, int R, T *canonical = nullptr\n) {",
    )
    edit(
        "        T sg = (mode == 1)",
        """        if constexpr (emit) {
            // The final full-equation check already loaded this solution at site id.
            for (int k=0;k<24;k++) canonical[(r * 2 * half_vol + id)*24+k] = xd[k];
        }
        T sg = (mode == 1)""",
    )
    # to64 occupies the first half-field of the pool in both final checks.
    old = "hop_fused_mrhs_k<double, Clover64, RT><<<grd, 128, 0, st>>>(hv, par, mode, ctx->d_links12_64, cl, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap, xin, xd, y, R);"
    emit = old.replace("RT>", "RT,true>").replace("y, R);", "y, R, folded_output);")
    edit(
        old,
        """if constexpr (RT == 16) {
            if (fold && mode == 4 && !rsc) {
                folded_output = to64 + size_t(hv)*24*16;
                """
        + emit
        + """
                return;
            }
        }
        """
        + old,
    )
