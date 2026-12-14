"""Measure selection cost of lowering the ratio threshold on all tables."""
from pathlib import Path
src=Path('digitbound.py').read_text()
src=src.replace("Path('inside/audit.log')","Path('inside/audit.log'),Path('moderate/audit.log')").replace("case='inside' if", "case=p.parent.name if").replace("case=='inside'","case in ('inside','moderate')").replace("v[14]=2.**-53","v[14]=2.**-53 if case=='inside' else 2.**-54+2.**-24")
a=src.index('w.writerow(')
b=src.index('files=',a)
src=src[:a]+"""w.writerow('case,table,before_bad,old_selections,old_misses,more_sensitive_selections,new_misses'.split(','))
"""+src[b:]
src=src[:src.index('        w.writerow([case')]+"""        careful=(abs(got)*4096<=split)&(split>0)
        w.writerow([case,t,sum(bad),sum(a|c),sum(bad&~(a|c)),sum(a|careful),sum(bad&~(a|careful))])
"""
exec(compile(src,'digitweakbound','exec'))
