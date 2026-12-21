"""Generate private experiments from GPU270's clean Pair12 kernel. No solver ABI changes."""

import sys
from pathlib import Path


def install(src, variant):
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(old)
        src = src.replace(old, new)

    if variant in ("edge", "combo"):
        # Residual factor a*K-(a-1)*I. Post step a*(x+Ky)-(a-1)*y.
        edit("out[k] = 2.f*out[k] - old;", "out[k] = 2.375f*out[k] - 1.375f*old;")
    if variant == "crest":
        edit("out[k] = 2.f*out[k] - old;", "out[k] = 2.625f*out[k] - 1.625f*old;")
    if variant in ("seed", "combo"):
        # First BiCGStab search direction equals r. Initialize p directly and
        # skip reading an initial zero v; do not skip the dot/breakdown test.
        edit(
            "cudaMemsetAsync(d_p, 0, nf*4, ctx->stream)",
            "cudaMemcpyAsync(d_p, d_r, nf*4, cudaMemcpyDeviceToDevice, ctx->stream)",
        )
        edit("CK_CLEAN(cudaMemsetAsync(d_v, 0, nf*4, ctx->stream));", "bool first_search = true;")
        edit(
            "            CK_CLEAN(cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream));\n            CK_CLEAN(cudaMemcpyAsync(d_bt,",
            """            if (!first_search) {
            CK_CLEAN(cudaMemcpyAsync(d_om, om, R*16, cudaMemcpyHostToDevice, ctx->stream));
            CK_CLEAN(cudaMemcpyAsync(d_bt,""",
        )
        edit(
            "            apply_inner(d_p, d_v); matvecs++;",
            """            }
            first_search = false;
            apply_inner(d_p, d_v); matvecs++;""",
        )
    if variant == "late":
        # Relax only the second correction; don't sacrifice a restart by
        # overspending the rounding budget on every inner solve.
        edit("? 5e-4 : 3e-6", "? (restarts == 2 ? 0.002 : 5e-4) : 3e-6")
    return src


if __name__ == "__main__":
    v = sys.argv[1]
    if v not in ("edge", "crest", "late", "seed", "combo"):
        raise ValueError(v)
    path = Path("bin", v, "clean.inc")
    path.parent.mkdir(exist_ok=True)
    path.write_text(install(Path("bin/shift/clean.inc").read_text(), v))
