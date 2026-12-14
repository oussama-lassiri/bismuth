"""Hold out partial cancellation within a single projection after testing the two screens."""
from pathlib import Path
src=Path('digitinside.py').read_text()
src=src.replace('Path("inside")','Path("moderate")').replace('1,tiny,-1,tiny','1,tiny,-1,2.**-24').replace('sink[14]=2*tiny','sink[14]=tiny+2.**-24')
exec(compile(src,'digitweak','exec'))
