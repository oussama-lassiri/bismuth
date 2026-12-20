import sys
from pathlib import Path

kind = sys.argv[1]
src = Path("bin", kind, "clean.inc").read_text()


def edit(a, b):
    global src
    if src.count(a) != 1:
        raise ValueError(a)
    src = src.replace(a, b)


edit('extern "C" {', '#include "gcro.cuh"\nextern "C" {')
s = "while (!has_nan && matvecs < max_iters && restarts < 14) {"
edit(
    s,
    """bool block272=gc && gc->enabled;
    if(block272){
        if(gc->ctx!=ctx || R!=16 || prec_mode!=4 || poly_length!=12)return -1;
        max_iters=20;
    }
    """
    + s,
)
s = "while (matvecs < lim_mv) {"
edit(
    s,
    """if(block272){
            if(cur_prec!=4)return -1;
            matvecs+=gc->cycle(apply_inner,d_r,d_dx,0.25*tol/max_rel);
            if(gc->calls>=2)max_iters=matvecs;
        }else """
    + s,
)
s = "if (out_matvecs) *out_matvecs = lm; if (lm > 0)"
edit(
    s,
    """if(gc && gc->enabled) apply_cl_inv_t_k<double,Clover64,RT><<<grd,128,0,st>>>(hv,R,ctx->d_cl64_inv+hv,ctx->ws_bo64,ctx->ws_xo64);
        """
    + s,
)
Path("bin/gcro/clean.inc").write_text(src)
