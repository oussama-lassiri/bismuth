"""Fresh unseen operators at different even dimensions after the implementation was frozen."""
from pathlib import Path
src=Path('holdout.py').read_text()
a=src.index('cases=[')
b=src.index('for n,seed,kind',a)
src=src[:a]+"""cases=[(256,584117,'near'),(340,2394441,'profile'),(416,706033,'random'),(532,2468977,'profile')]
"""+src[b:]
src=src.replace('if n==516:', 'if n==532:')
exec(compile(src,'digseeds','exec'))
