from pathlib import Path
src=Path('project.py').read_text()
src=src.replace("engines=['project','ob','blis','original','mkl']","engines=['mkl','original','blis','ob','final']")
src=src.replace("Path('projection')","Path('repeat')").replace("'projection.csv'","'repeat.csv'").replace('(4,5,64)','(4,5)')
exec(compile(src,'repeat','exec'))
