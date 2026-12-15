# Can a norm screen save the re-projection cost?

15 December 2026. **Reject a full-row or full-column retry based on these
estimates.** On the substituted 800 single, even with access to measured
projection errors, the Frobenius estimate flagged 176 of 441 entries,
touching all 28 dense operators. Taking entrywise absolute values before
summing still flagged 91 and touched 27 of 28. On the six-table controls
the same two estimates flagged 1191 and 607 of 2646 entries. The signed
projection discrepancy exceeded tolerance at none of those 2646 entries.
This is strong evidence against using either estimate to choose complete
projections for this dataset. It does not rule out finer-grained bounds.

## What was measured

Used [#13](https://github.com/oussama-lassiri/bismuth/pull/13)
`e65410f7961260b261f4708f6e236c45857116c5` because its compact workspace
holds the dense matrices before the final trace. This private workspace
layout is version-specific. Do not apply the exporter to #14. Recreate
the rounded diagonal products with one binary64 scale per component.
Estimate the residuals dU and dV by subtracting the stored projections U
and V from the [split-product reference](../check_tables.py) in extended
precision. Reduce the following terms in binary64, completely outside timing.

For each sink and source let the bilinear dot be a sum without conjugation.
The projection contribution to the table error is the negative sum of
dU·V, U·dV and dU·dV. The l2 estimate uses a product of norms for each dot.
The l1 estimate sums the absolute values of its complex products. Signed
uses the magnitude of the sum of all three terms. The threshold is
1e-12/(1+1e-12) times the magnitude of the observed complex output.

These are retrospective estimates using rounded residuals and no outward
rounding. The final accumulation error is outside the calculation. Neither
estimated quantity is a general accuracy certificate. Computing the signs
already requires both sets of residuals. Selecting the three misses by
index would be invalid. The next viable direction is a cheaper exact
component repair or producing residuals during projection.

In each group, count flagged entries, distinct sink and source indices and
the number of dense operands among those indices before any quarter-turn
sharing. The last two columns give the zero-based signed flags and maximum
signed discrepancy relative to the observed magnitude.

```csv
case,l2,rows,cols,dense,l1,rows,cols,dense,signed,rows,cols,dense,ids,max_relative
batch_0,213,21,21,28,111,19,21,28,0,0,0,0,,1.105805e-13
batch_1,238,21,21,28,132,21,20,27,0,0,0,0,,8.117616e-14
batch_2,169,21,21,28,70,19,20,27,0,0,0,0,,1.778655e-13
batch_3,206,21,21,28,98,21,21,28,0,0,0,0,,3.966025e-14
batch_4,195,21,21,28,100,21,17,27,0,0,0,0,,1.544630e-13
batch_5,170,21,21,28,96,21,19,28,0,0,0,0,,1.629432e-13
hold284_0,29,13,14,25,18,9,13,21,0,0,0,0,,1.389030e-14
hold632_0,196,21,21,28,120,21,21,28,0,0,0,0,,2.384945e-14
single_0,176,21,20,28,91,18,19,27,3,3,2,4,139 427 428,9.956883e-11
```

## Reproduction on a fresh scratch copy

Use the [BUW harness and inputs](../TABLE_STREAM_20261215.md) with all
seven substituted pairs, plus the 284 and 632 [holdouts](README.md). Place
the scripts in a new scratch subdirectory directly under the working
directory with structured, hold284, hold632 and check_tables.py. The
instrumented runner writes two temporary files in its working directory
for each invocation. Run only on a fresh copy. The Rust build used the
same flags as #13. SHA-256 for the library, modified runner and binary
respectively are

```text
8fc2afdc12fb98a8ad63fb8aaa555672cce82f8ff612dc69328c3e6536cf1334
5c8b41c2005c92f7451e213865eb46b4eff2078157201b88ba17b2ab418c3a98
38e178551e05a6b8cf95b2fb39f04d01d8cbb7743f4921dd717c5dac8ceb72cf
```

```diff
--- a/bench_openblas.rs
+++ b/bench_openblas.rs
@@ -761,6 +761,17 @@
     let nthreads = std::thread::available_parallelism().map_or(1, |x| x.get());
     let (jobs, dir) = load_jobs(a, &kind, n);
     let nj = jobs.len();
+    if engine == "audit-projections" {
+        let j = &jobs[a.u("index",0)];
+        let mut work = vec![];
+        let mut out = [[0.;2];441];
+        meson_correlators(n,&j.sink.views(),&j.src.views(),&j.f,&j.r,&mut work,&mut out);
+        let nn=n*n;
+        assert_eq!(work.len(),28*nn+441*nn.div_ceil(4096));
+        write_bin(Path::new("observed.bin"), &out);
+        write_bin(Path::new("rounded.bin"), &work[..28*nn]);
+        return
+    }
     let ref_path = dir.join(format!("ref_mkl_{kind}_n{n}.bin"));
     let mut outs = vec![vec![[f64::NAN; 2]; M * M]; nj];
     let mut times = Vec::new();
```

```sh
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=1 taskset -c 1-4 python3 estimate.py single hold284 hold632 batch
OPENBLAS_NUM_THREADS=1 python3 count.py
```

### estimate.py

```python
"""Untimed, retrospective estimate for a possible projection error screen.
Observe the distance to the independent split-product reference. Never use
these estimates to skip the existing cancellation checks or to certify an answer.
"""
import numpy as np
from pathlib import Path
import csv, subprocess, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_tables as ct


def side(d,n,source,tag,name,rounded):
    exact=ct.project(d,n,name,tag,source)
    block=np.empty(exact.shape,dtype=np.complex128)
    x=ct.read(d/name,'<c16',n,n).T
    diag=ct.read(d/f'ops_{tag}_diag.bin','<f8',7,n)
    for i,w in enumerate(diag):
        z=(np.roll(w,n//2) if source else w)[:,None]*x
        block[i]=(z if source else z.T).ravel()
    block[7:]=rounded
    err=np.asarray(exact-block,dtype=np.complex128)
    assert np.linalg.norm(err) <= 1e-12*np.linalg.norm(block)
    return block,err


def screen(cell,root,n,idx):
    batch=cell=='batch'
    d=root/f's3_nev{n//4}'
    suffix=f'b{idx}' if batch else 'single'
    tag=f't{19+idx}' if batch else 't24'
    subprocess.run(['./bench_openblas','tables','--engine','audit-projections',
                    '--kind','batch6' if batch else 'single','--data',str(root),
                    '--nev',str(n//4),'--n',str(n),'--index',str(idx)],check=True)
    observed=ct.read(Path('observed.bin'),'<c16',21,21)
    rounded=ct.read(Path('rounded.bin'),'<c16',28,n*n)
    u,du=side(d,n,False,tag,f'F_{suffix}.bin',rounded[:14])
    v,dv=side(d,n,True,'t16',f'R_{suffix}.bin',rounded[14:])
    norms=lambda a: np.linalg.norm(a,axis=1)
    uv=np.outer(norms(v),norms(du))
    vu=np.outer(norms(dv),norms(u))
    both=np.outer(norms(dv),norms(du))
    target=1e-12/(1+1e-12)*abs(observed)
    # Calculate in binary64 on residuals, not on two large full tables.
    left=-v@du.T
    right=-dv@u.T
    mixed=-dv@du.T
    correction=left+right+mixed
    componentwise=abs(v)@abs(du).T+abs(dv)@abs(u).T+abs(dv)@abs(du).T
    assert np.all(abs(correction) <= (uv+vu+both)*1.00001)
    assert np.all(componentwise <= (uv+vu+both)*1.00001)
    print(cell,idx,'norm',np.sum(uv+vu+both>target),'absolute',np.sum(componentwise>target),
          'signed',np.sum(abs(correction)>target),'sink_only',np.sum(abs(left)>target),
          'source_only',np.sum(abs(right)>target),'max',np.max(abs(correction)/abs(observed)),flush=True)
    path=Path(f'{cell}_{idx}.csv')
    with path.open('x') as out:
        wr=csv.writer(out)
        wr.writerow(['index','magnitude','tolerance','sink_l2','source_l2','mixed_l2','l1','sink_re','sink_im','source_re','source_im','correction_abs'])
        wr.writerows(zip(range(441),*[x.ravel() for x in (abs(observed),target,uv,vu,both,componentwise,
                              left.real,left.imag,right.real,right.imag,abs(correction))]))


if __name__=='__main__':
    for cell in sys.argv[1:]:
        n=int(cell[4:]) if cell.startswith('hold') else 800
        for idx in range(6 if cell=='batch' else 1):
            screen(cell,Path('..')/(cell if cell.startswith('hold') else 'structured'),n,idx)
```

### count.py

```python
"""Read the untimed projection diagnostics. Output counts and work fractions."""
from pathlib import Path
import numpy as np
import sys

def summary(p):
    data = np.genfromtxt(p, names=True, delimiter=',')
    assert (data['index']==np.arange(441)).all()
    target = data['tolerance']
    row = [p.stem]
    for b in [data['sink_l2']+data['source_l2']+data['mixed_l2'],data['l1'],data['correction_abs']]:
        active = (b>target).reshape(21,21)
        left = np.flatnonzero(active.any(axis=0))
        right = np.flatnonzero(active.any(axis=1))
        row.extend([active.sum(),len(left),len(right),int(sum(left>=7)+sum(right>=7))])
    row.append(' '.join(map(str,np.flatnonzero(data['correction_abs']>target))))
    row.append('%.6e'%np.max(data['correction_abs']/data['magnitude']))
    print(','.join(map(str,row)))

if __name__=='__main__':
    print("case,l2,rows,cols,dense,l1,rows,cols,dense,signed,rows,cols,dense,ids,max_relative")
    for p in sorted(Path(__file__).parent.glob('*_?.csv')): summary(p)
```
