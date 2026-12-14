"""Preserve the exact threshold including NaNs and the final short vector."""
import shutil
from pathlib import Path
shutil.copytree('../project/src','scan/src')
p=Path('scan/src/complex.rs')
s=p.read_text()
a=s.index('            let mut ok = true;',s.index('fn project('))
b=s.index('            for (g,tile)',a)
s=s[:a]+'''            #[target_feature(enable="avx2")]
            fn valid(x: &[f64]) -> bool {
                x.iter().fold(true, |ok, v| ok & (v.abs() <= 1e135))
            }
            // SAFETY: project is dispatched only after checking AVX2.
            let ok = (0..3).all(|i| unsafe { valid(col[i*lda..][..len].as_flattened()) });
            if !ok { bad.store(true,Relaxed); return }
'''+s[b:]
p.write_text(s)
