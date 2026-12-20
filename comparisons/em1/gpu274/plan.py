"""Predeclared matched schedule; unscored calibration uses distinct input IDs."""

FIELDS = ["0x52662a", "0x52662b"]
VARIANTS = {"DUET": "duet", "FLOW": "flow", "GPU8": "base"}


def actual(mass, method):
    if method == "DUET":
        return "GPU6" if mass == "charm" else "GPU12"
    return "GPU12" if method == "FLOW" else method


def schedule(mass, smoke):
    rivals = ["MG"] if mass == "light" else ["BiCGStab", "MG", "GCR"]
    controls = ["GPU8", "FLOW"] if mass == "light" else ["GPU8"]
    arms = [(m, 16) for m in ["DUET"] + controls]
    arms += [(m, w) for m in rivals for w in (1, 4, 16)]
    fields = ["0x526600"] if smoke else FIELDS
    if not smoke:
        for i, field in enumerate(fields):
            for m, w in arms:
                if m not in VARIANTS:
                    tag = f"Prime274{mass}{i}{m}{w}"
                    yield {
                        "field": field,
                        "batch": tag,
                        "t": 7 + 8 * i,
                        "method": m,
                        "width": w,
                        "phase": "prime",
                    }
    for k in range(1 if smoke else 3):
        offset = k * len(arms) // 3
        ordered = arms[offset:] + arms[:offset]
        for i, field in enumerate(fields):
            for m, w in ordered[::-1] if i else ordered:
                yield {
                    "field": field,
                    "batch": f"Z274{i}{mass}{k}",
                    "t": 2 if smoke else 8 * (k + 1),
                    "method": m,
                    "width": w,
                    "phase": "smoke" if smoke else "rank",
                }
