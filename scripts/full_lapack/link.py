"""Link C objects with the Rust C ABI, without a vendor runtime."""

import re
from collections import defaultdict
from pathlib import Path
from subprocess import DEVNULL, check_output, run

from numpy_abi import numpy_aliases


RUST_API = re.compile(r"(?:LAPACKE_|bismuth_|cblas_|openblas_|goto_)\w+|[a-z][a-z0-9_]*_")
# Netlib's real eigensolver passes the ill-conditioned EIG cases that the
# native real-to-complex QR path does not. Leave the normal Rust build intact.
NETLIB_PRIORITY = {
    f"{precision}geev_" for precision in ("s", "d")
} | {
    f"LAPACKE_{precision}geev{suffix}"
    for precision in ("s", "d") for suffix in ("", "_work")
}
RENAMES = {
    f"{routine}__": f"{routine}_"
    for routine in ("clarft_lvl2", "dlarft_lvl2", "slarft_lvl2", "zlarft_lvl2",
                    "droundup_lwork", "sroundup_lwork")
}
RENAMES.update({
    name: f"bismuth_f2c_{name}"
    for name in ("cladiv_", "zladiv_", "clatm2_", "zlatm2_", "clatm3_", "zlatm3_",
                 "cdotc_", "zdotc_", "lsamen_", "ilaenv_", "ilaenv2stage_",
                 "iparam2stage_", "iparmq_")
})
OBJECT_RENAMES = {
    "cbdsqr.o": {"slartg_": "bismuth_f2c_cbdsqr_lartg_"},
    "dgeev.o": {"dgeev_": "bismuth_f2c_dgeev_"},
    "sgeev.o": {"sgeev_": "bismuth_f2c_sgeev_"},
}


def symbols_by_object(*objects, defined_only):
    exports = defaultdict(set)
    symbols = check_output(
        ["nm", "-g", "-P", "-A", *(["--defined-only"] if defined_only else []), *objects],
        stderr=DEVNULL, text=True,
    )
    for line in symbols.splitlines():
        obj, desc = line.rsplit(": ", 1)
        symbol, *_ = desc.split()
        exports[obj].add(symbol)
    return exports


def link(directory, output, rust, netlib_objects, extra_objects, cc, numpy_reference):
    rust_exports = {
        symbol for member, symbols in symbols_by_object(rust, defined_only=True).items()
        if ".bismuth." in member
        for symbol in symbols if RUST_API.fullmatch(symbol)
    }
    if "dgemm_" not in rust_exports:
        raise RuntimeError("Rust archive is missing the Bismuth C ABI")

    priority = rust_exports & NETLIB_PRIORITY
    rust_exports -= priority
    if priority:
        weakened = directory / "libbismuth-core-weakened.a"
        run(["objcopy", *[f"--weaken-symbol={s}" for s in sorted(priority)], rust, weakened],
            check=True)
        rust = weakened

    c_exports = set()
    retained = []
    objects = netlib_objects + extra_objects
    translated = {str(obj) for obj in netlib_objects if not obj.name.endswith(".f.o")}
    references = symbols_by_object(*objects, defined_only=False)
    for obj, symbols in symbols_by_object(*objects, defined_only=True).items():
        mapping = RENAMES | OBJECT_RENAMES.get(Path(obj).name, {})
        renames = references[obj] & mapping.keys() if obj in translated else set()
        symbols = {mapping[s] if s in renames else s for s in symbols}
        fallback = symbols - rust_exports
        if not fallback:
            continue
        overlap = symbols & rust_exports
        if overlap or renames:
            # Keep unrelated definitions in a multi-symbol C object, but bind
            # any overlapping definitions, including from Netlib, to Rust.
            filtered = directory / "filtered" / Path(obj).relative_to(directory)
            filtered.parent.mkdir(parents=True, exist_ok=True)
            run([
                "objcopy", *[f"--redefine-sym={s}={mapping[s]}" for s in sorted(renames)],
                *[f"--weaken-symbol={s}" for s in sorted(overlap)], obj, filtered,
            ], check=True)
            obj = filtered
        retained.append(obj)
        c_exports.update(symbol for symbol in fallback if not symbol.startswith("bismuth_f2c_"))

    exports = directory / "exports.map"
    if not NETLIB_PRIORITY <= c_exports:
        raise ValueError(f"Missing Netlib eigensolvers: {sorted(NETLIB_PRIORITY - c_exports)}")
    canonical = rust_exports | c_exports
    aliases = numpy_aliases(numpy_reference, canonical) if numpy_reference else {}
    public = "".join(f"    {name};\n" for name in sorted(canonical | aliases.keys()))
    exports.write_text("{\n  global:\n" + public + "  local: *;\n};\n")
    defsyms = [
        arg for name, original in sorted(aliases.items())
        for arg in ("-Xlinker", f"--defsym={name}={original}")
    ]
    temporary = output.with_suffix(".tmp")
    run([
        cc, "-shared", "-Wl,-z,defs,-Bsymbolic-functions,-soname,libbismuth.so",
        "-Xlinker", "--version-script", "-Xlinker", exports, *defsyms, "-o", temporary, *retained,
        "-Wl,--whole-archive", rust, "-Wl,--no-whole-archive",
        "-lgcc_s", "-lutil", "-lrt", "-lpthread", "-lm", "-ldl",
    ], check=True)
    temporary.replace(output)
    print(f"{output}: {len(rust_exports)} Rust and {len(c_exports)} Netlib exports")
    if aliases:
        print(f"Added {len(aliases)} NumPy ILP64 aliases")
