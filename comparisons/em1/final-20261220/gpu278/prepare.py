"""Generate private benchmark translation units from the immutable GPU266 export."""

from pathlib import Path

from fold import install

src = Path("bismuth/gpu/dirac_gpu.cu").read_text()


def edit(old, new):
    global src
    if src.count(old) != 1:
        raise ValueError(f"changed source anchor: {old}")
    src = src.replace(old, new)


# Both sides of the polynomial identity must use the same length.
edit("int steps = (cur_prec == 4) ? 8 : 2;", "int steps = (cur_prec == 4) ? poly_length : 2;")
edit("int deg = (cur_prec == 4) ? 7 : 1;", "int deg = (cur_prec == 4) ? poly_length - 1 : 1;")
edit("prev_max_rel) cur_prec = 0;", "prev_max_rel) { ++mode_changes; cur_prec = 0; }")
install(edit)
Path("bin/clean.inc").write_text(src)


def span(start, end, group):
    a = src.index(start)
    b = src.index(end, a) + len(end)
    body = src[a:b]
    edit(body, f"trace.begin({group}, ctx->stream);\n{body}\ntrace.end(ctx->stream);")


for args in ("d_p, d_v", "d_s, d_t"):
    code = "apply_inner(" + args + "); matvecs++;"
    span(code, code, 0)
for args in ("d_r0, d_v, h_red2, nullptr", "d_t, d_s, h_red2, h_n2"):
    code = "CK_CLEAN(dot_coal(" + args + "));"
    span(code, code, 1)
for op in ("p", "s"):
    name = f"bicg_{op}_upd_fast_k"
    (last,) = [line.strip() for line in src.splitlines() if name + "<32>" in line]
    span(f"if (rtile == 1) {name}<1>", last, 2)
span("if (rtile == 1) bicg_xr_norm_rho_k<1>", "CK_CLEAN(cudaStreamSynchronize(ctx->stream));", 3)
span("int deg = (cur_prec == 4)", "d_to, d_sc, d_xe64);", 4)
Path("bin/profile.inc").write_text(src)
