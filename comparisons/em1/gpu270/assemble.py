"""Adapt only the scratch copy of the exact GPU269 kit pinned in package.sh."""

import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(name, old, new):
    path = root / name
    text = path.read_text()
    if old not in text:
        raise ValueError(old)
    path.write_text(text.replace(old, new))


with (root / "REVISION").open("a") as f:
    print("GPU270 Light: see shift.py, stream.py and challenge.py", file=f)
edit("base/fields.rs", "0x526601), (24, 0x526602", "0x526603), (24, 0x526604")
edit(
    "build.sh",
    "bash compile.sh",
    'bash compile.sh\nfor v in shift stream both; do bash make_variant.sh "$v"; done',
)
edit(
    "build.sh",
    "sha256sum bin/* ",
    "find bin -type f -print0 | sort -z | xargs -0 sha256sum > build.sha256\nsha256sum ",
)
edit("build.sh", "link.txt}} > build.sha256", "link.txt}} >> build.sha256")
edit("trials.py", "engine, args):", 'engine, args, variant="base"):')
edit(
    "trials.py",
    '    if engine == "profile":',
    """    if variant != "base":
        require(variant in ("shift","stream","both") and engine in ("clean","slice"), "variant")
        lib = Path("bin",variant,"lib269_clean.so")
        env["LD_LIBRARY_PATH"] = str(lib.parent.resolve()) + ":" + env["LD_LIBRARY_PATH"]
    if engine == "profile":""",
)
edit("slices.py", "0x526601", "0x526603")
edit("slices.py", '"GPU8"', '"PAIR12"')
edit("slices.py", 't["degree"] == 8', 't["degree"] == 12')
edit(
    "slices.py",
    'lines = launch(folder, name, "slice", args)',
    """if method == "PAIR12":
                args[3] = "GPU12"
            lines = launch(folder, name, "slice", args, "shift" if method == "PAIR12" else "base")""",
)
edit(
    "slices.py",
    '    tiles = records(lines, "TILE ")',
    """    suffix = "/bin/shift/lib269_clean.so" if method == "PAIR12" else "/libquda.so"
    require(any(l.startswith("LOADED ") and l.endswith(suffix) for l in lines), "slice engine")
    tiles = records(lines, "TILE ")""",
)
edit(
    "gpu.sbatch",
    "profile) folders=(smoke smoke-charm smoke-light profile)",
    "rank) folders=(smoke smoke-light rank)",
)
edit("gpu.sbatch", "rank|slice-charm|slice-light)", "slice-light)")
p = root / "gpu.sbatch"
p.write_text(
    p.read_text().split('if test "$phase" = profile;')[0]
    + """if test "$phase" = rank; then
    python3 -u challenge.py smoke
    python3 -u slices.py light small
    python3 -B regression.py
    python3 -u challenge.py rank
else
    python3 -u slices.py light
fi
echo "PASS $phase"
"""
)
edit("submit.sh", "bi269-", "bi270-")
p = root / "submit.sh"
p.write_text(
    "".join(
        l
        for l in p.read_text().splitlines(True)
        if not l.startswith(("submit profile", "submit slice-charm"))
    )
)
for name in ("collect.sh", "status.sh"):
    edit(name, "prep profile rank slice-charm slice-light", "prep rank slice-light")
edit(
    "collect.sh",
    "smoke smoke-charm smoke-light profile rank slice-charm slice-light",
    "smoke smoke-light rank slice-light",
)
(root / "checks.py").unlink()
(root / "replay.sh").write_text("""#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for phase in rank slice-light; do sha256sum --quiet -c "$phase.sha256"; done
python3 -B challenge.py smoke replay
python3 -B slices.py light small replay
python3 -B regression.py
python3 -B challenge.py rank replay
python3 -B slices.py light replay
""")
p = root / "screen.py"
s = p.read_text()
p.write_text(
    "import math\nimport hashlib\nfrom trials import require\n\n\n"
    + s[s.index("def validate(") : s.index("def analyze(")].rstrip()
    + "\n"
)
p = root / "trials.py"
s = p.read_text().split("def run_visit(")[0]
p.write_text(
    (s[: s.index("def schedule(")] + s[s.index("def launch(") :])
    .replace("Frozen GPU269 visit orders and one-process launches", "GPU270 one-process launches")
    .replace('FIELDS = ["0x526601", "0x526602"]\n', "")
    .rstrip()
    + "\n"
)
