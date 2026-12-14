"""Research mode only. Keep the existing output and emit a second exact trace on new projections."""
from pathlib import Path
src=Path('protected/main.rs').read_text()
lib=Path('../refine/src/cholesky.rs').read_text()
helpers=lib[lib.index('fn dot_parts('):lib.index('#[test]\nfn long_trace_matches_short_dot')]
src=src.replace('fn main() {',helpers+'\nfn main() {')
a=src.index('                        let mut sum = ',src.index('let mask=bismuth'))
b=src.index('                    }\n                    for c in 0..2',a)
src=src[:a]+'''                        let read = |k:usize| (lhs[k],rhs[k%n*n+k/n]);
                        let re=long_dot((0..n*n).flat_map(|k| {
                            let ([x,y],[u,v])=read(k); [(x,u),(-y,v)]
                        }));
                        let im=long_dot((0..n*n).flat_map(|k| {
                            let ([x,y],[u,v])=read(k); [(x,v),(y,u)]
                        }));
                        println!("ALTERNATE {table},{i},{re},{im}");
''' +src[b:]
src=src.replace('let mut delta=0u8;', 'let delta=0u8;')
Path('protected/alternate.rs').write_text(src)
