"""One-thread deterministic outputs for a mixed zero column at ordinary magnitudes."""
import hashlib, csv, sys, subprocess
from pathlib import Path
src=Path('checkreuse.py').read_text()
# Preserve both initial binaries. Build only the new one and run all three.
src=src.replace("['original','reuse']","['scale']").replace("for tag in ('original','reuse'):","for tag in ('original','reuse','scale'):")
exec(compile(src,'scaled','exec'))
