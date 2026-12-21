"""Score validated times for one mass, device and timing boundary at a time."""

import math
from statistics import median


def score(candidate, rivals, fields, rounds, samples):
    """Match by (field, round, arm); never infer the expected roster from results.

    samples yields (field, round, arm, elapsed) *after* numerical, input-hash,
    provenance and timing checks. This function does not certify those checks.
    """
    arms = [candidate, *rivals]
    fields, rounds = list(fields), list(rounds)
    if len(arms) < 2 or any(not v or len(set(v)) != len(v) for v in (arms, fields, rounds)):
        raise ValueError("empty or duplicate schedule")
    expected = {(f, r, a) for f in fields for r in rounds for a in arms}
    times = {}
    for f, r, a, t in samples:
        key = f, r, a
        if key not in expected or key in times:
            raise ValueError(f"unexpected or duplicate sample: {key}")
        if type(t) not in (float, int) or not 0 < t < math.inf:
            raise ValueError(f"invalid elapsed time: {key}")
        times[key] = t
    if expected != times.keys():
        raise ValueError(f"missing sample: {next(iter(expected - times.keys()))}")
    ratios = {}
    for f in fields:
        for a in arms[1:]:
            paired = [times[f, r, candidate] / times[f, r, a] for r in rounds]
            if not all(0 < x < math.inf for x in paired):
                raise ValueError("unrepresentable ratio")
            ratios[f, a] = paired
    limiting = max(ratios, key=lambda k: median(ratios[k]))
    return ratios, limiting, median(ratios[limiting])
