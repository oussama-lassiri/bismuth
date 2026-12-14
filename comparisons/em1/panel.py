"""Experimental generalization of PR 1's direct conjugate projection to groups of four."""
from pathlib import Path
src=Path('src/complex.rs')
s=src.read_text()
pr=Path('../work/src/complex.rs').read_text()
a,b='pub fn zgemm(', '/// Single-complex GEMM,'
code=pr[pr.index(a):pr.index(b)]
code=code.replace('crate::has_avx2_fma()', 'is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")')
code=code.replace('(1..=4).contains(&n)', '(1..=64).contains(&n)')
code=code.replace('    let mut rows = vec![[[0.;2];4];m];','    let mut rows = vec![[0.;2];m*n];\n    let groups = n.div_ceil(4);')
code=code.replace('];TILE];','];TILE*groups];')
code=code.replace('pack[..len].iter_mut()', 'pack[j/4*len..][..len].iter_mut()').replace('entry[0][j],entry[1][j],entry[2][j]','entry[0][j%4],entry[1][j%4],entry[2][j%4]')
code=code.replace('rows.chunks_mut(3)', 'rows.chunks_mut(3*n)')
a=code.index('            let mut sums =')
b=code.index('        });',a)
code=code[:a]+'''            for (g,tile) in pack[..len*groups].chunks_exact(len).enumerate() {
                let mut sums = [[[0.;4];3];3];
                for (p,depth) in tile.chunks(kb).enumerate() {
                    // SAFETY: CPU features, three columns and all depth entries are checked above.
                    unsafe { bismuth_ukr_c64_3x4_projection(&col[p*kb..],lda,depth,&mut sums); }
                }
                for (row,[x,y,z]) in dst.chunks_exact_mut(n).zip(&sums[3*q-base..]) {
                    for (j,a) in row[4*g..].iter_mut().take(4).enumerate() {
                        a[0] += x[j]-y[j]; a[1] += z[j]-x[j]-y[j];
                    }
                }
            }
'''+code[b:]
code=code.replace('rows[i][j]','rows[i*n+j]')
src.write_text(s[:s.index('pub fn zgemm(')]+code+s[s.index('/// Single-complex GEMM,'):])
