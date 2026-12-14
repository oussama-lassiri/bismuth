"""Fresh-process projection sweep. Extend holdouts by adding columns to the same spins."""
from pathlib import Path
src=Path('project.py').read_text()
src=src.replace("engines=['project','ob','blis','original','mkl']","engines=['ob','final','blis','original','mkl']")
src=src.replace("Path('projection')","Path('widths')").replace("'projection.csv'","'widths.csv'")
src=src.replace("for n in (4,5,64):","for n in range(1,9):").replace("'sap' if n==4","'sap' if n<=4")
src=src.replace('b.astype(np.clongdouble)','b[:8].astype(np.clongdouble)')
src=src.replace('/proj/bench_openblas','/width/bench_openblas')
exec(compile(src,'widths','exec'))
