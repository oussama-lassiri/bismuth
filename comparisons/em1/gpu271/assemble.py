"""Rebase the isolated runner on the byte-pinned GPU270 archive."""

import sys
from pathlib import Path

home = Path(sys.argv[1])


def edit(name, *changes):
    file = home / name
    body = file.read_text()
    for before, after in changes:
        if before not in body:
            raise ValueError(f"{name}: missing {before}")
        body = body.replace(before, after)
    file.write_text(body)


a = ("0x526603", "0x526608")
b = ("0x526604", "0x526609")
primary = ("PAIR12", "CREST12")
edit("base/fields.rs", a, b)
edit(
    "challenge.py",
    a,
    b,
    ('f"V{f}l{k}"', 'f"Z{f}l{k}"'),
    ("STREAM12", "EDGE12"),
    ('"stream"', '"edge"'),
    ("BOTH12", "CREST12"),
    ('"both"', '"crest"'),
    ("treatment PAIR12", "treatment CREST12"),
    ('times["PAIR12/16"]', 'times["CREST12/16"]'),
    ('"PAIR12/arm"', '"CREST12/arm"'),
    ("DECISION PAIR12", "DECISION CREST12"),
    ("ratios = []", "ratios, incumbent = [], []"),
    (
        'if arm.startswith("MG/"):',
        """if arm == "PAIR12/16":
                incumbent.append(median(paired))
            if arm.startswith("MG/"):""",
    ),
    (
        "if not smoke:\n        print(",
        """if not smoke:
        print("DECISION CREST12 / PAIR12 worst paired median", max(incumbent), "lead", max(incumbent) < 1)
        print(""",
    ),
)
edit("trials.py", ("GPU270", "GPU271"), ('"stream","both"', '"edge","crest"'))
edit("slices.py", a, primary, ("/bin/shift/", "/bin/crest/"), ('"shift"', '"crest"'))
edit("regression.py", primary)
edit(
    "build.sh",
    (
        'for v in shift stream both; do bash make_variant.sh "$v"; done',
        'bash make_variant.sh shift\nfor v in edge crest; do bash compile271.sh "$v"; done',
    ),
)
edit("submit.sh", ("bi270-", "bi271-"))
edit(
    "REVISION",
    (
        "GPU270 Light: see shift.py, stream.py and challenge.py",
        "GPU271 Light: see shift.py, accelerate.py and challenge.py",
    ),
)
edit(
    "README.md",
    a,
    b,
    ("GPU270", "GPU271"),
    ("gpu270", "gpu271"),
    ("parent GPU269", "parent GPU270"),
    ("shift, stream and combined", "shift, edge and crest"),
    ("**PAIR12**", "PAIR12"),
    (
        "- STREAM12: plain GPU12 plus packing in the search-vector kernels and one avoided copy.",
        "- EDGE12: use 2.375K−1.375I instead of 2K−I on the six shifted steps.",
    ),
    (
        "- BOTH12: paired filter plus fused packing; retains the initial correction copy.",
        "- **CREST12**: use 2.625K−1.625I, selected after local screening.",
    ),
    ("Divide PAIR12", "Divide CREST12"),
    ("No substituting BOTH12", "Require a separate lead vs PAIR12. No substituting EDGE12"),
    ("PAIR12 vs MG/16", "CREST12 vs MG/16"),
)
