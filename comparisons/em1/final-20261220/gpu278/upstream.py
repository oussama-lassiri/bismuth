"""Resolve upstream on the connected staging host, never on a timed worker."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone

# The default QUDA-LapH branch need not contain the implementation.
GIT = {
    "quda": ("https://github.com/lattice/quda.git", "develop"),
    "quda_laph": ("https://github.com/cosmon-collaboration/quda_laph.git", "develop"),
    "openblas": ("https://github.com/OpenMathLib/OpenBLAS.git", "release"),
}
OPENQCD = "https://luscher.web.cern.ch/luscher/openQCD/"


def git_source(name):
    url, branch = GIT[name]
    output = subprocess.check_output(
        ["git", "ls-remote", url, "HEAD", "refs/heads/" + branch, "refs/tags/*"],
        timeout=45, text=True,
    )
    refs = {ref: sha for sha, ref in map(str.split, output.splitlines())}
    tags = [r for r in refs if re.fullmatch(r"refs/tags/v?\d+\.\d+\.\d+", r)]
    info = {"url": url, "head": refs["HEAD"], "track": branch}
    if tags:
        latest = max(tags, key=lambda tag: tuple(map(int, re.findall(r"\d+", tag))))
        info.update(tag=latest.split("/")[-1], tag_commit=refs.get(latest + "^{}", refs[latest]))
    pin = info["tag_commit"] if branch == "release" else refs["refs/heads/" + branch]
    if not re.fullmatch("[0-9a-f]{40}", pin):
        raise ValueError("invalid upstream commit")
    return dict(info, pin=pin)


def download(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def openqcd_source():
    page = download(OPENQCD).decode("utf-8")
    (archive,) = re.findall(
        r'href="(openQCD-[0-9.]+\.tar\.gz)"[^>]*>[^<]*</a>\s*\(latest stable release\)', page
    )
    data = download(OPENQCD + archive)
    if not data.startswith(b"\x1f\x8b"):
        raise ValueError("expected gzip")
    return dict(url=OPENQCD + archive, track="stable", pin=hashlib.sha256(data).hexdigest())


def check(name, expected=None, checkout=None):
    info = openqcd_source() if name == "openqcd" else git_source(name)
    if expected is not None and info["pin"] != expected:
        raise ValueError(f"{name} stale pin {expected}; current {info['pin']}. Review and rebuild.")
    if checkout:
        if name == "openqcd":
            raise ValueError("use --expect with the local archive SHA256")
        def git(*args):
            return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()
        if git("rev-parse", "HEAD") != info["pin"] or git("status", "--porcelain", "--untracked-files=all"):
            raise ValueError(f"{name} checkout differs from clean {info['pin']}")
    return dict(info, project=name, scope="source-only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=[*GIT, "openqcd"])
    parser.add_argument("--expect", help="full Git commit, or SHA256 of the stable openQCD tarball")
    parser.add_argument("--checkout", help="require this Git tree to be clean at the selected pin")
    args = parser.parse_args()
    try:
        record = check(args.project, args.expect, args.checkout)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Unverified upstream: {error}")
    # Separate timestamp so version-identical packages remain reproducible.
    print(datetime.now(timezone.utc).isoformat(), args.project, record["pin"], file=sys.stderr)
    print(json.dumps(record, sort_keys=True))
