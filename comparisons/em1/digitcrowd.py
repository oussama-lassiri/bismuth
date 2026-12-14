"""One more unseen test after the largest-path screen. A sequence of lost terms."""
from pathlib import Path
src=Path('digitinside.py').read_text()
src=src.replace('Path("inside")','Path("crowd")').replace('f[:4,0]','f[:35,0]').replace('0,:4]=[1,tiny,-1,tiny]','0,:35]=[1]+[tiny]*32+[-1,2.**-10]').replace('7,:4,0]=blocks[7,0,:4]','7,:35,0]=blocks[7,0,:35]').replace('sink[14]=2*tiny','sink[14]=32*tiny+2.**-10')
exec(compile(src,'digitcrowd','exec'))
