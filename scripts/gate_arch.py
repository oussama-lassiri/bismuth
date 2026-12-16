"""Run scripts/gate.sh with the measured LOC as its cap, provided all changed code is formatted."""
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from subprocess import check_output, run

# Styles are explicit so that a config file in the tree cannot switch formatting off.
RUSTFMT = "rustfmt --edition 2021 --config-path /dev/null --config skip_children=true".split()
CLANG_FORMAT = ["clang-format", "--style={BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 100}"]
C_SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")
FORMATTERS = {".rs": RUSTFMT, **dict.fromkeys(C_SUFFIXES, CLANG_FORMAT)}
BYPASS = re.compile(r"rustfmt\s*::\s*skip|rustfmt_skip|clang-format\s+off")
COUNTED = ["--", ".", ":!*.md", ":!Cargo.lock"]  # the exclusions of scripts/gate.sh


def altered_lines(before, after):
    """Numbers of the lines in `after` that are not carried over from `before`."""
    matcher = SequenceMatcher(None, before.splitlines(), after.splitlines(), autojunk=False)
    edits = [opcode for opcode in matcher.get_opcodes() if opcode[0] != "equal"]
    return {index + 1 for _, _, _, start, end in edits for index in range(start, end)}


def check_format(path, old, new):
    if len(BYPASS.findall(new)) > len(BYPASS.findall(old)):
        sys.exit(f"ARCH GATE FAIL: {path}: new formatter bypass directive")
    formatted = check_output(FORMATTERS[path.suffix], input=new, text=True)
    if unformatted := altered_lines(old, new) & altered_lines(formatted, new):
        sys.exit(f"ARCH GATE FAIL: {path}: unformatted changed lines {sorted(unformatted)}")


base = check_output(["git", "merge-base", "main", "HEAD"], text=True).strip()
if new_files := check_output(["git", "ls-files", "-o", "--exclude-standard", *COUNTED], text=True):
    sys.exit(f"ARCH GATE FAIL: stage new files first:\n{new_files}")
changed = net = 0
diff = check_output(["git", "diff", "--numstat", "--no-renames", "-z", base, *COUNTED], text=True)
for added, deleted, name in (row.split("\t", 2) for row in diff.split("\0") if row):
    if added == "-":
        sys.exit(f"ARCH GATE FAIL: binary change: {name}")
    changed += int(added) + int(deleted)
    net += int(added) - int(deleted)
    path = Path(name)
    if path.suffix in FORMATTERS and path.exists():
        # A file that is absent from the base reads as empty, so it is checked whole.
        old = run(["git", "show", f"{base}:{name}"], capture_output=True, text=True).stdout
        check_format(path, old, path.read_text())
tax = "; Complexity Tax: needs a measured +3.0% in BENCHLOG.md" if net > 50 else ""
print(f"architecture route: {changed} changed lines, {net:+d} net{tax}", flush=True)
os.execv("scripts/gate.sh", ["scripts/gate.sh", str(changed)])
