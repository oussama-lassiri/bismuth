"""Disable selection in the diagnostic build. Reproject every pair and score the
separate alternate result, keeping the ordinary capture byte for byte."""
from pathlib import Path
src = Path('digitcross.py').read_text()
# Keep the analytic two-axis construction and existing data.
base = Path('digitmany.py').read_text()
base = base.replace('    if name==\'norm\':','    if False:')
src = src.replace("Path('digitmany.py').read_text()", 'base')
exec(compile(src,'digitforce','exec'))
