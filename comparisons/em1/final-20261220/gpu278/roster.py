"""GPU278 cases and search space, frozen before any A100 result of this campaign."""

from typing import NamedTuple


class Case(NamedTuple):
    mass: str
    csw: str
    tag: str  # Duet policy: GPU10 Em1, GPU12 Light, GPU6 Charm
    fields: dict  # lattice size -> tuning field, then two held-out fields
    laph: bool  # eigenvectors of each field, or one random orthonormal basis as in GPU276


SMALL = ("0x526600", "0x527601", "0x527602")
CASES = {
    # kappa = 0.13270 and c_sw of the Em1 ensemble; m0 = 1 / (2 kappa) - 4
    "em1": Case("-0.23210248681235912", "1.9095187", "GPU10", {8: SMALL, 24: ("em1-t30", "em1-t48", "em1-t58")}, True),
    "light": Case("-0.33", "1.769", "GPU12", {8: SMALL, 24: ("0x526601", "0x527641", "0x527642")}, False),
    "charm": Case("0.15", "1.769", "GPU6", {8: SMALL, 24: ("0x526601", "0x527641", "0x527642")}, False),
}


def basis(case, field, n):
    return f"laph-{field}" if CASES[case].laph else f"basis{n}"


class Arm(NamedTuple):
    method: str
    width: int = 16
    precision: int = 4
    recon: int = 12
    restart: int = 8
    levels: int = 0
    vectors: int = 24
    block: int = 4
    pre: int = 2
    post: int = 2
    coarse_pct: int = 25
    mma: int = 0  # 1 coarse Dslash, 2 also transfer, 3 also collapse
    precondition: int = 2

    def settings(self):
        return " ".join(map(str, self[1:]))


MG = Arm("MG", levels=2)
BICG = Arm("BiCGStab")
GCR = Arm("GCR")
BLOCKS = (1, 2, 3, 4, 6)
# Always confirmed, whatever the tuning field says.
INCUMBENTS = {
    "em1": ["bicg-h16", "mg-k24"],
    "light": ["bicg-h16", "mg-k24", "mg-base"],
    "charm": ["bicg-h16", "bicg-h16-r18"],
}


def ours(arm):
    return arm.startswith("DUET")


def blocks(arm):
    return int(arm.split("-z")[1]) if "-z" in arm else 0


def library(arm):
    return "bin/duet2" if blocks(arm) else "bin/duet"


def roster(case):
    """DUET1 is the GPU276 engine; DUET2-zN the new one with N blocks in z. Everything else is QUDA."""
    tag = CASES[case].tag
    arms = {"DUET1": Arm(tag), **{f"DUET2-z{k}": Arm(tag) for k in BLOCKS}}
    mg = {
        "mg-base": MG,
        "mg-w4": MG._replace(width=4),
        "mg-w8": MG._replace(width=8),
        "mg-r18": MG._replace(recon=18),
        "mg-coarse": MG._replace(mma=1),
        "mg-relaxed": MG._replace(pre=0, post=4, coarse_pct=40),
        "mg-k24": MG._replace(width=4, restart=24, pre=0, post=8, coarse_pct=10),
        "mg-k24-w8": MG._replace(width=8, restart=24, pre=0, post=8, coarse_pct=10),
        "mg-k24-w16": MG._replace(restart=24, pre=0, post=8, coarse_pct=10),
    }
    half = BICG._replace(precision=2)
    bicg = {
        "bicg-h16": half,
        "bicg-h16-r18": half._replace(recon=18),
        "bicg-h16-r8": half._replace(recon=8),
        "bicg-h8": half._replace(width=8),
        "bicg-h8-r18": half._replace(width=8, recon=18),
        "bicg-h4": half._replace(width=4),
        "bicg-s16": BICG,
        "bicg-s8": BICG._replace(width=8),
    }
    gcr = {
        "gcr-h16": GCR._replace(precision=2),
        "gcr-h16-r18": GCR._replace(precision=2, recon=18),
        "gcr-h8-k24": GCR._replace(precision=2, width=8, restart=24),
        "gcr-s16": GCR,
    }
    if case == "em1":
        return {**arms, **bicg, **gcr, **mg}
    if case == "light":  # GPU276 screened 17 multigrid and one BiCGStab setting here; the other BiCGStab settings are new
        return {**arms, **bicg, **{k: mg[k] for k in ("mg-base", "mg-relaxed", "mg-k24", "mg-k24-w8", "mg-k24-w16")}}
    if case == "charm":  # GPU276 screened 20 settings here; its four finalists and the two nearest
        return {**arms, **{k: bicg[k] for k in ("bicg-h16", "bicg-h16-r18", "bicg-h8", "bicg-h8-r18", "bicg-s16", "bicg-h4")}}
    raise ValueError("case")
