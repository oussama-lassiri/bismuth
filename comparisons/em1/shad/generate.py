"""Insert SHAD only in the experimental sixteen-lane Pair12 build."""

from pathlib import Path

src = Path("bin/pair.inc").read_text()


def replace(a, b):
    global src
    if src.count(a) != 1:
        raise ValueError(a)
    src = src.replace(a, b)


s = "static int solve_schur_dev_locked(DiracGpuCtx *ctx, int R, int prec_mode, double tol, int max_iters, int *out_matvecs, int *out_restarts, double *out_gpu_ms);"
replace(
    s,
    'extern "C++" {\n#include "space.cuh"\n#include "extract.cuh"\n#include "project.cuh"\n#include "probe.cuh"\n}\n'
    + s,
)
s = "while (!has_nan && matvecs < max_iters && restarts < 14) {"
replace(s, "if(space && space->k && max_iters>28) max_iters=28;\n    " + s)
s = "CK_CLEAN(cudaMemsetAsync(d_xe64, 0, nf*8, ctx->stream));"
replace(
    s,
    """if(space) {
        if(space->owner!=ctx || R!=16 || prec_mode!=4 || poly_length!=12) return -1;
        stage_tail(ctx);
    }
    """
    + s,
)
s = "CK_CLEAN(cudaMemcpyAsync(d_r0, d_r, nf*4, cudaMemcpyDeviceToDevice, ctx->stream));"
replace(s, "if(cur_prec==4) project_shad(d_r,0);\n            " + s)
for x, y in [("p", "v"), ("s", "t")]:
    old = f"apply_inner(d_{x}, d_{y}); matvecs++;"
    capture = "if(space) space->capture(d_p,matvecs);\n            " if x == "p" else ""
    replace(old, capture + old + f" if(cur_prec==4) project_shad(d_{y},1);")
s = "f32_accum_to_f64_k<<<grd_vec24, 256, 0, ctx->stream>>>(ctx->half_vol, R, is_soa1, d_to, d_sc, d_xe64);"
replace(s, "if(cur_prec==4) project_shad(d_to,2);\n            " + s)
s = "if (out_matvecs) *out_matvecs = lm; if (lm > 0)"
replace(
    s,
    """if(space && space->k) apply_cl_inv_t_k<double,Clover64,RT><<<grd,128,0,st>>>(hv,R,ctx->d_cl64_inv+hv,ctx->ws_bo64,ctx->ws_xo64);
        """
    + s,
)
Path("bin/shad/clean.inc").write_text(src)
