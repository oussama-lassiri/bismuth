"""Hold out a flat stretch of partial products that hide terms above one ulp of 1."""
from pathlib import Path
src=Path('digitinside.py').read_text()
src=src.replace('Path("inside")','Path("plateau")').replace('n=160','n=256').replace('nev40','nev64').replace("'160'","'256'").replace("'40'","'64'")
src=src.replace('tiny=2.**-54','tiny=2.**-49').replace('f[:4,0]','f[:128,0]').replace('0,:4]=[1,tiny,-1,tiny]','0,:128]=[1]*40+[tiny]*47+[-1]*40+[2.**-4]').replace('7,:4,0]=blocks[7,0,:4]','7,:128,0]=blocks[7,0,:128]').replace('sink[14]=2*tiny','sink[14]=47*tiny+2.**-4')
exec(compile(src,'digitplateau','exec'))
