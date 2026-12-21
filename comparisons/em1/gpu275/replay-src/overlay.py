from pathlib import Path

src = Path("replay-src")
dst = Path("bin/replay")


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


# Reuse Duet's exact opposite-parity gather and scaled storage implementation.
hop = (
    Path("duet-src/duet.cuh")
    .read_text()
    .split("template<int parity, bool add=false>")[1]
    .split("    if constexpr(add)")[0]
)
hop = edit(hop, "duet_hop", "replay_even")
hop = edit(
    hop,
    "float *sum, float a) {",
    "const float *rhs, float *dx, float2 weight) {\n    constexpr int parity=0;",
)
(dst / "update.cuh").write_text("template<bool last>" + hop + (src / "update.inc").read_text())

s = Path("bin/clean.inc").read_text()
s = edit(
    s,
    "struct DiracGpuCtx {",
    '#include "state.cuh"\nstruct DiracGpuCtx {\n    Replay plan; bool bypass=false;',
)
tag = "// 100% COALESCED multi-RHS reduction"
s = edit(s, tag, '#include "duet.cuh"\n#include "update.cuh"\n' + tag)
s = edit(s, 'extern "C" {', '#include "train.cuh"\nextern "C" {')
s = edit(
    s,
    "    double prev_max_rel =",
    "    int cursor=0; bool replaying=prec_mode==4 && R==16 && !ctx->bypass;\n    double prev_max_rel =",
)
s = edit(s, "restarts < 14", "restarts < (replaying ? 65 : 14)")
tag = "        if ((cur_prec == 1 || cur_prec == 3 || cur_prec == 4) && restarts > 2"
s = edit(s, tag, '#include "teacher.inc"\n' + tag.replace("if (", "if (!replaying && "))
tag = "            CK_CLEAN(cudaMemcpyAsync(d_r0, d_r, nf*4"
s = edit(s, tag, '#include "cycle.inc"\n#include "cycle.cuh"\n' + tag)
s = edit(
    s,
    "== -1 || rc == -2) return;",
    "== -1 || rc == -2 || (rc && prec_mode==4 && R==16 && !ctx->bypass)) return;",
)
s = edit(
    s,
    "if (rc == -1 || rc == -2) return rc; else if",
    "if (rc == -1 || rc == -2 || (rc && prec_mode==4 && R==16 && !ctx->bypass)) return rc; else if",
)
# The original full solver undoes exceptional rescaling only on its output.
# A second solve on the same buffers must see the *original* source magnitude.
tag = "ctx->ws_xo64, ctx->ws_sc); }"
s = edit(
    s,
    tag,
    """ctx->ws_xo64, ctx->ws_sc);
        f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, prec_mode == 2, ctx->ws_be64, ctx->ws_sc);
        f64_scale_rhs_k<<<gv, 256, 0, st>>>(hv, R, prec_mode == 2, ctx->ws_bo64, ctx->ws_sc); }""",
)
(dst / "clean.inc").write_text(s)
