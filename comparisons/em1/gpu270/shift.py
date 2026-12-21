"""Experimental paired polynomial. Applied to generated GPU269 clean.inc only."""


def install(src):
    # At even k replace K by 2K-I. Final (odd) application remains x-Kz.
    # Both altered modes read their own output slot before writing it.
    def change(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(old)
        src = src.replace(old, new)

    change(
        "typename ClT = Clover32>\n__global__ void hop_fused_mrhs_fp16_k(",
        "typename ClT = Clover32, bool shift = false>\n__global__ void hop_fused_mrhs_fp16_k(",
    )
    change(
        "    if (y_out_f32) {\n        float *po",
        """    if constexpr (shift) {
        size_t i = size_t(s)*24*R + r;
        // mode 0: read the old scaled even site. mode 3: old FP32 correction.
        // No neighbour reads this site in this odd-to-even kernel.
        float scale = mode == 0 ? y_sc[size_t(s)*R+r] : 1.f;
        #pragma unroll
        for (int k=0;k<24;k++) {
            size_t j = i + k*R;
            float old = mode == 0 ? __half2float(y_out[j])*scale : y_out_f32[j];
            out[k] = 2.f*out[k] - old;
        }
    }
    if (y_out_f32) {
        float *po""",
    )
    for mode in (0, 3):
        prefix = (
            "hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, "
            + str(mode)
            + ","
        )
        (line,) = [line.strip() for line in src.splitlines() if prefix in line]
        alt = line.replace("k<RT>", "k<RT,Clover16,true>")
        change(line, f"if (cur_prec == 4 && !(k & 1)) {{ {alt} }} else {{ {line} }}")
    return src
