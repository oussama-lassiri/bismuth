"""New controls for exponent handling. Generate only after fixing the variant."""
from pathlib import Path
src=Path('holdout.py').read_text()
a=src.index('cases=[')
b=src.index('for n,seed,kind',a)
src=src[:a]+"""cases=[(260,8054491,'profile'),(324,7422907,'near'),(384,910075,'random'),(516,666371,'profile')]
"""+src[b:]
exec(compile(src,'fresh','exec'))
