"""Diagnostic only. Record each exact trigger before applying a projection correction."""
from pathlib import Path
import shutil
import subprocess
shutil.copytree('../refine/src','protected/src')
p=Path('protected/src/complex.rs')
s=p.read_text()
a=s.index('fn verify_cancelled(')
b=s.index('\n}',a)
body=s[a:b]
for k,bit in [('re',1),('im',2)]:
    marker=f'let {k} = crate::cholesky::table_dot'
    assert body.count(marker)==1
    body=body.replace(marker,f'PROTECT[x].fetch_or({bit},std::sync::atomic::Ordering::Relaxed);\n            '+marker)
p.write_text(s[:a]+body+s[b:]+"""
pub static PROTECT: [std::sync::atomic::AtomicU8; 441] =
    [const {std::sync::atomic::AtomicU8::new(0)};441];
""")
subprocess.run(['python3','probe.py'],check=True)
s=Path('probe.rs').read_text()
s=s.replace('let before=*z;',"""let before=*z;
                    let mask=bismuth::complex::PROTECT[i].swap(0,std::sync::atomic::Ordering::Relaxed);
                    let mut delta=0u8;""")
s=s.replace('if kappa > a.f("limit") {','if mask != 3 && kappa > a.f("limit") {')
s=s.replace('*z=sum.map(|[a,b]| a+b);',"""for (component,[hi,lo]) in sum.into_iter().enumerate() {
                            let bit=1<<component;
                            if (hi+lo).to_bits()!=before[component].to_bits() {
                                delta |= bit;
                                if mask & bit == 0 { z[component]=hi+lo; }
                            }
                        }""")
s=s.replace('println!("PROBE ','''for c in 0..2 {
                        if mask & (1<<c)!=0 {assert_eq!(before[c].to_bits(),z[c].to_bits());}
                    }
                    println!("MASK {table},{i},{mask},{delta}");
                    println!("PROBE ''')
assert 'PROTECT[i]' in s and 'mask & bit' in s
Path('protected/main.rs').write_text(s)
