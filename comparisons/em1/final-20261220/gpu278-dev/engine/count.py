"""Static instruction mix per kernel of a library: count.py LIB [filter...]"""
import re, collections, subprocess, sys
text = subprocess.run(["cuobjdump", "-sass", sys.argv[1]], capture_output=True, text=True).stdout
cur, C = None, collections.OrderedDict()
for l in text.splitlines():
    if m := re.search(r"Function : (\S+)", l): cur = C.setdefault(m[1], collections.Counter()); continue
    if cur is not None and (m := re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+(?:\{)?\s*(?:@!?U?P\d\s+)?([A-Z0-9_.]+)", l)): cur[m[1]] += 1
for k, c in C.items():
    if any(f in k for f in sys.argv[2:]):
        g = collections.Counter()
        for a, b in c.items():
            if a not in ("NOP", "BRA"): g["HADD2.F32" if a.startswith("HADD2.F32") else a.split(".")[0]] += b
        print(k[:34].ljust(36), sum(g.values()), "DP", sum(v for a, v in g.items() if a[0] == "D" and a != "DEPBAR"), g.most_common(9))
