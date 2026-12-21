"""Private 16-lane Light benchmark overlay. Never edit production sources."""

import hashlib
import sys
from pathlib import Path

src = Path("bin/crest/clean.inc").read_bytes()
if (
    hashlib.sha256(src).hexdigest()
    != "0b1bd78a71ebfb80276471427e42aa823e46e4b9e7dbb55986ca64a8d0ddbe32"
):
    raise ValueError("unexpected control")
s = src.decode()


def change(old, new):
    global s
    if s.count(old) != 1:
        raise ValueError(old)
    s = s.replace(old, new)


kind = sys.argv[1]
if kind not in ("flow", "trace"):
    raise ValueError(kind)
change("bool shift = false>", "bool shift = false, bool accumulate = false>")
anchor = "const float *__restrict__ x_diag_f32, float *__restrict__ y_out_f32, int R\n) {"
change(anchor, anchor.replace("int R", "int R, float *__restrict__ sum=nullptr"))
anchor = "out[k] = 2.625f*out[k] - 1.625f*old;"
change(
    anchor,
    anchor
    + """
            // First correction a*z, second (a*K+1-a)*z. The odd
            // intermediate is already in registers, not another field.
            if constexpr (accumulate) sum[j] += 2.625f*old + out[k];""",
)
anchor = (
    "            CK_CLEAN(cudaMemcpyAsync(d_r0, d_r, nf*4, cudaMemcpyDeviceToDevice, ctx->stream));"
)
change(anchor, '#include "flow.cuh"\n' + anchor)
out = Path("bin", kind)
out.mkdir(exist_ok=True)
(out / "clean.inc").write_text(("#define FLOW_TRACE\n" if kind == "trace" else "") + s)
