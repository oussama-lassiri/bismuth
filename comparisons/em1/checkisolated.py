"""Use the existing rational oracle and the final branch's two reductions."""
from pathlib import Path
src=Path('src/cholesky.rs').read_text()
section=src[src.index('fn dot_parts('):src.index('#[test]\nfn long_trace_matches_short_dot')]
oracle=Path('../work/comparisons/meson/check_dot.py').read_text()
a=oracle.index("source = Path")
b=oracle.index('fn main()')
oracle=oracle[:a]+"""code = section + r'''
"""+oracle[b:]
oracle=oracle.replace("exe = path.with_suffix('')","exe = path.parent/'bench_openblas'")
exec(compile(oracle,'inverse_oracle','exec'),dict(section=section))
test=oracle.replace('d = abs(number())','d = 1.0').replace('inverse_dot(p.map(|xy| (xy[0], xy[1])), row[0])','table_dot(4096, p.map(|xy| (xy[0], xy[1])))')
test=test.replace("[(64, 'd', -1074), (32, 'f', -149)]","[(64, 'd', -1074)]")
exec(compile(test,'long_oracle','exec'),dict(section=section))
s=Path('../verify/checklong.py').read_text()
s=s[:s.index("src=Path(")]+'fn=section\n'+s[s.index('main=r'):].replace('inverse_dot(t,1.)','long_dot(t)').replace('inverse_dot([','long_dot([').replace('].into_iter(),1.)','].into_iter())')
exec(compile(s,'long_extremes','exec'),dict(section=section))
