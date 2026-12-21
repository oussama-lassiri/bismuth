"""Correct narrowly identified defects in the shipped Netlib C translations."""

from hashlib import sha256


def pivot_fix(amax, isnan):
    pivot = f"    kp1 = {amax}(n, &rwork[1], &c__1);\n".encode()
    following = (f"\n/*     ==================================================================. */\n"
                 f"\n    if ({isnan}(&maxc2nrm)) {{\n").encode()
    # The Fortran assigns the norm of the selected column before testing it.
    return pivot + following, pivot + b"    maxc2nrm = rwork[kp1];\n" + following


FIXES = {
    "cgeqp3rk.c": pivot_fix("isamax_", "sisnan_"),
    "zgeqp3rk.c": pivot_fix("idamax_", "disnan_"),
    "sstemr.c": (b"if (scale = 0.0) scale = 1.;", b"if (scale == 0.0) scale = 1.;"),
}


def translated_source(source, generated):
    fix = FIXES.get(source.name)
    if not fix:
        return source
    before, after = fix
    raw = source.read_bytes()
    count = raw.count(before)
    if count == 0:
        return source
    if count != 1:
        raise ValueError(f"{source}: ambiguous translation patch ({count} matches)")
    fixed = raw.replace(before, after)
    # The same digest is part of the object path, so changed patches or source
    # contents cannot reuse a stale object even if the source mtime is restored.
    output = generated / sha256(fixed).hexdigest() / source.name
    output.parent.mkdir(exist_ok=True)
    if not output.exists() or output.read_bytes() != fixed:
        output.write_bytes(fixed)
    return output
