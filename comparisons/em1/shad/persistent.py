"""Generate device-callable versions of the pinned Pair12 loop bodies."""

import sys
from pathlib import Path

src = Path("bin/pair.inc").read_text()


def body(name, stride):
    start = src.index("__global__ void " + name + "(")
    text = src[src.rindex("template", 0, start) : src.index("\n}", start) + 2]
    text = text.replace("__global__ void " + name, "__device__ __forceinline__ void pam_" + name)
    if stride:
        tid = "int tid = blockIdx.x * blockDim.x + threadIdx.x;"
        if text.count(tid) != 1:
            raise ValueError(name)
        text = (
            text.replace("(int half_vol", "(int tid,int half_vol")
            .replace("(\n    int half_vol", "(int tid,\n    int half_vol")
            .replace(tid, "")
        )
    # Inter-phase spinor writes must be visible after grid.sync; do not use
    # read-only texture loads on mutable memory or promise disjoint phases.
    return text.replace("__ldg(", "pam_load(").replace("__restrict__", "")


parts = ["template<class T> __device__ __forceinline__ T pam_load(const T* p) { return *p; }"]
for name in (
    "pack_scaled_fp16_k",
    "hop_fused_mrhs_fp16_k",
    "bicg_p_upd_fast_k",
    "bicg_s_upd_fast_k",
    "dot_coal_mrhs_k",
    "bicg_xr_norm_rho_k",
):
    parts.append(body(name, name not in ("dot_coal_mrhs_k", "bicg_xr_norm_rho_k")))
pos = src.index('extern "C"')
src = (
    src[:pos]
    + "\n#include <cooperative_groups.h>\n"
    + "\n".join(parts)
    + '\n#include "pam.cuh"\n'
    + src[pos:]
)
old = "        while (matvecs < lim_mv) {"
if src.count(old) != 1:
    raise ValueError("loop")
src = src.replace(
    old,
    """        if (cur_prec==4 && R==16 && poly_length==12) {
            PamArgs args{ctx->half_vol,ctx->d_links12_h,ctx->d_cl_inv_h,ctx->d_fwd,ctx->d_bwd,
                         ctx->d_twrap,d_hx,d_ht,d_sx,d_st,d_r,d_r0,d_p,d_v,d_s,d_t,d_dx,
                         (PamState*)d_to,inner_tol,lim_mv-matvecs};
            CK_CLEAN(pam_launch(args,ctx->stream,act,h_red,matvecs));
        } else while (matvecs < lim_mv) {""",
)
variant = sys.argv[1]
if variant == "pam-os":
    # The last even hop depends only on the already synchronized odd array.
    # Produce one site/lane directly in its reduction owner's loop. No block
    # reads another block's output until the barrier following the dot product.
    needle = "for (int s = s0; s < half_vol; s += stride_s) {"
    dot = parts[-2]
    if dot.count(needle) != 1:
        raise ValueError("dot stride")
    hook = dot.replace(
        "pam_dot_coal_mrhs_k(", "pam_dot_coal_mrhs_k(PamArgs args,float *x,float *out,"
    )
    hook = hook.replace(
        needle,
        needle
        + """
            pam_hop_fused_mrhs_fp16_k<16>(s*16+r,args.n,0,2,args.links,args.cl,args.fw,args.bw,
                args.tw,args.ht,args.st,nullptr,nullptr,nullptr,nullptr,x,out,16);""",
    )
    src = src.replace(dot, "")
    Path("bin/pam-os/reduce.cuh").write_text(hook)
elif variant != "pam":
    raise ValueError("variant")
Path("bin", variant, "clean.inc").write_text(src)
