"""Feed each packed stencil directly from its preceding BiCGStab update."""


def install(src):
    # Specialize only the private 16-lane polynomial path. The original FP32
    # arrays remain live for BiCGStab and as the final diagonal input.
    def change(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(old)
        src = src.replace(old, new)

    start = src.index("__global__ void pack_scaled_fp16_k(")
    scale = src[src.index("    float mx", start) : src.index("\n}", start)]
    for op, buf in (("p", "p"), ("s", "s_v")):
        name = f"bicg_{op}_upd_fast_k"
        start = src.index("__global__ void " + name)
        end = src.index("\n}", start)
        orig = src[start:end]
        packed = orig.replace("\n) {", ", __half *out_h = nullptr, float *scale = nullptr\n) {")
        packed += f"""
    if (out_h) {{
        const float *pi = {buf} + (size_t)s * 24 * R + r;
        {scale}
    }}"""
        change(orig, packed)
        (launch,) = [l.strip() for l in src.splitlines() if name + "<16>" in l]
        change(launch, launch[:-2] + ", cur_prec == 4 ? d_hx : nullptr, d_sx);")
    pack = "pack_scaled_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, R, xin, d_hx, d_sx);"
    change(pack, "if (RT != 16 || cur_prec != 4) " + pack)
    # First post-correction step consumes d_dx. It does not need a full D2D copy
    # unless the shifted recurrence reads the previous FP32 value in place.
    if "k<RT,Clover16,true>" not in src:
        change("cudaMemcpyAsync(d_to, d_dx, nf*4, cudaMemcpyDeviceToDevice, ctx->stream);", "")
        change(
            "ctx->half_vol, R, d_to, d_hx, d_sx);",
            "ctx->half_vol, R, k ? d_to : d_dx, d_hx, d_sx);",
        )
    return src
