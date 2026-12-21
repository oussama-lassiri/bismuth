"""Map a wheel's prefixed ILP64 symbols to the same canonical definitions."""

import re
from subprocess import check_output


SYMBOL = re.compile(r"scipy_([A-Za-z][A-Za-z0-9_]*)64_", re.ASCII)


def numpy_aliases(reference, canonical):
    aliases = {}
    errors = []
    exports = check_output(
        ["nm", "-D", "--defined-only", "--format=posix", "--with-symbol-versions", reference],
        text=True,
    )
    for line in exports.splitlines():
        symbol, kind, *_ = line.split()
        name, versioned, _ = symbol.partition("@")
        if not (name.startswith("scipy_") and name.endswith("64_")):
            continue
        match = SYMBOL.fullmatch(name)
        if not match or versioned or name in aliases or kind not in {"T", "W", "i"}:
            errors.append(f"{symbol}: invalid or ambiguous function export")
            continue
        # The wheel adds the prefix and suffix to the exact canonical ABI
        # spelling. A pre-existing trailing underscore is part of that spelling.
        original = match[1]
        if original not in canonical:
            errors.append(f"{symbol}: no canonical export {original}")
            continue
        aliases[name] = original
    if not aliases and not errors:
        errors.append("no scipy_*64_ exports")
    if errors:
        raise ValueError(f"{reference}: " + "\n".join(errors))
    return aliases
