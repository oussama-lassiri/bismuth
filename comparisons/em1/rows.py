"""Preserve original enumeration, replace repeated k/n and k%n with outer column, inner row."""
from pathlib import Path
src=Path('src/complex.rs')
s=src.read_text()
a=s.index('    let get = ',s.index('fn verify_cancelled('))
b=s.index('\n}',a)
trial=s[a:b].replace('idx: usize, k: usize','idx: usize, col: usize, row: usize').replace('let (op, lead, base) =','let k = col*n+row;\n        let (op, lead, base) =')
trial=trial.replace('k % n * n + k / n','row*n+col').replace('d[k % n]','d[row]').replace('d[k / n]','d[col]')
trial=trial.replace('        let b3 =','        let entries = (0..n).flat_map(|col| (0..n).map(move |row| (col, row)));\n        let b3 =')
old='(0..nn).flat_map(|k| { let (u, w) = (get(true, i, k), get(false, j, k))'
assert trial.count(old)==2
trial=trial.replace(old,'entries.clone().flat_map(|(c, r)| { let (u, w) = (get(true, i, c, r), get(false, j, c, r))')
src.write_text(s[:a]+trial+s[b:])
