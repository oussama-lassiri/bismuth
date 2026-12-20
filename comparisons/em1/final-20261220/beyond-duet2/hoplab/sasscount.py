#!/usr/bin/env python3
"""Count sm_80 instructions per kernel in `cuobjdump -sass` output: sasscount.py file name-fragment..."""
import re, sys, collections
text = open(sys.argv[1], errors="replace").read().split("Function : ")
groups = [("fp32", r"^(FMUL|FADD|FFMA|FMNMX|FCHK|FSET|FCMP|FSWZADD|FSEL|MUFU)"), ("half", r"^(HFMA2|HADD2|HMUL2|HMNMX2|HSET2)"),
          ("convert", r"^(F2F|I2F|F2I)"), ("load", r"^(LDG|LD|LDS|LDL|LDC)"), ("store", r"^(STG|ST|STS|STL)"),
          ("integer", r"^(IADD|IMAD|IMUL|SHL|SHR|SHF|LOP|LOP3|ISCADD|LEA|PRMT|BMSK|POPC|FLO|BREV|UIADD|XOR|AND|OR|CS2R|S2R|ISETP|ICMP|SEL|MOV|UMOV|IABS|IMNMX|SGXT)"),
          ("branch", r"^(BRA|EXIT|RET|CALL|JMP|BSSY|BSYNC|NOP|WARPSYNC|BREAK|BPT)")]
for want in sys.argv[2:]:
    for f in text[1:]:
        name = f.split("\n", 1)[0].strip()
        if want != name: continue
        ops = re.findall(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_]+)", f)
        c = collections.Counter(ops)
        tot = sum(c.values())
        row = {g: sum(n for o, n in c.items() if re.match(p, o)) for g, p in groups}
        rest = tot - sum(row.values())
        print(f"{name[:44]:44s} total {tot:5d}  " + "  ".join(f"{g} {n}" for g, n in row.items()) + f"  other {rest}")
        if "-v" in sys.argv: print("   ", dict(c.most_common(30)))
