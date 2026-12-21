"""Frozen GPU276 search space. No parameters learned from confirmation fields."""

from typing import NamedTuple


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
BISMUTH = ("GPU8", "DUET", "REPLAY")
INCUMBENTS = {"charm": ["bicg-s16", "bicg-h16"], "light": ["mg-base"]}


def roster(mass):
    if mass not in INCUMBENTS:
        raise ValueError("mass")
    arms = {"GPU8": Arm("GPU8")}
    for name in BISMUTH[1:]:
        arms[name] = Arm("GPU6" if mass == "charm" else "GPU12")
    if mass == "charm":
        for tag, base in (("bicg", BICG), ("gcr", GCR)):
            for prec, size in (("s", 4), ("h", 2)):
                for w in (4, 8, 16):
                    arms[f"{tag}-{prec}{w}"] = base._replace(precision=size, width=w)
            for recon in (8, 18):
                arms[f"{tag}-h16-r{recon}"] = base._replace(precision=2, recon=recon)
        arms["gcr-h8-k24"] = GCR._replace(precision=2, width=8, restart=24)
    arms["mg-base"] = MG
    arms["mg-fp32"] = MG._replace(width=8, precondition=4)
    arms["mg-mma"] = MG._replace(mma=2)
    if mass == "light":
        arms.update(
            {
                "mg-w4": MG._replace(width=4),
                "mg-w8": MG._replace(width=8),
                "mg-r8": MG._replace(recon=8),
                "mg-r18": MG._replace(recon=18),
                "mg-32": MG._replace(width=8, vectors=32),
                "mg-coarse": MG._replace(mma=1),
                "mg-packed": MG._replace(mma=3),
                "mg-fp32-mma": MG._replace(width=8, precondition=4, mma=2),
                "mg-relaxed": MG._replace(pre=0, post=4, coarse_pct=40),
                "mg-k24": MG._replace(width=4, restart=24, pre=0, post=8, coarse_pct=10),
                "mg-three": MG._replace(width=8, block=2, levels=3),
                "mg-three-mma": MG._replace(width=8, block=2, levels=3, mma=2),
                "mg-fast": MG._replace(width=8, vectors=32, pre=0, post=4, coarse_pct=40, mma=2),
                "bicg-h16": BICG._replace(precision=2),
            }
        )
    return arms
