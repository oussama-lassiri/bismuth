"""One-axis and two-axis experiments in a comparison binary."""
from pathlib import Path
src = Path('paths/norm/bench_openblas.rs').read_text()
src = src.replace('let mut v = [[0f64;2];2];','let mut v = [[0f64;2];2]; let mut sums = v;')
src = src.replace('v[i/h][j] = v[i/h][j].max(rows[i]*peaks[2*i+j]);','''let weight = rows[i]*peaks[2*i+j];
                v[i/h][j] = v[i/h][j].max(weight);
                sums[i/h][j] += weight;''')
src = src.replace('Cross(_))),v)', 'Cross(_))),v,sums)')
src = src.replace('for (q,y) in b { for &(p,x) in &a {','for (q,y,u) in b { for &(p,x,t) in &a {')
src = src.replace('v=v.max(x[i][j^q]*y[j][i^p]);','''let score = if cfg!(both_axes) { t[i][j^q]*u[j][i^p] }
                else { (x[i][j^q]*u[j][i^p]).max(t[i][j^q]*y[j][i^p]) };
            v=v.max(score);''')
for tag in ['axis','both']:
    p = Path('paths')/tag
    p.mkdir()
    (p/'bench_openblas.rs').write_text(src)
