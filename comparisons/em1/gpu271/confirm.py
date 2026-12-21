"""Replay the separate third field; no data pooling or substitution."""

import statistics

from analyze import read

ids, devices = {}, set()
ratios = []
for k in range(3):
    pair = []
    for arm in ("shift", "crest"):
        warm, scored = read(f"Q{k}", arm, 12, ids, devices)
        pair.append(scored["delivery_ms"] / 16)
        print(k, arm, pair[-1], scored["mv"], max(*warm["cpu"], *scored["cpu"]))
    ratios.append(pair[1] / pair[0])
print("Confirmation ratios", ratios, "median", statistics.median(ratios))
