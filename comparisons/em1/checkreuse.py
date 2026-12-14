"""One CPU ensures deterministic summation. Compare every solution bit and reported residual."""
from pathlib import Path
import subprocess
import hashlib
src=Path('manufactured.rs').read_text()
src=src.replace('let start=Instant::now();','''if n>1 {b[n/2].fill([[[0.;2];3];4]);x[n/2].fill([[[0.;2];3];4]);}
        let start=Instant::now();''')
src=src.replace('let rel=(err/norm).sqrt();','let rel=if norm==0. { assert_eq!(err,0.); 0. } else {(err/norm).sqrt()};')
src=src.replace('assert!(stats.converged);','''assert!(stats.converged);
        let mut bytes=Vec::new();
        for a in got.iter().flatten().flatten().flatten().flatten(){ bytes.extend(a.to_le_bytes()); }
        std::fs::write(format!("reuse-{open}.bin"),bytes).unwrap();
        let (invalid,st)=solve_mrhs_bicgstab(&op,&b,f64::NAN,1);
        assert!(!st.converged && invalid.iter().flatten().flatten().flatten().flatten().all(|&x| x==0.));
        b[n-1][0][0][0][0]=f64::NAN;
        let (invalid,st)=solve_mrhs_bicgstab(&op,&b,1e-10,1);
        assert!(!st.converged && invalid.iter().flatten().flatten().flatten().flatten().all(|&x| x==0.));
''')
Path('checkreuse.rs').write_text(src)
for tag in ['original','reuse']:
    folder=Path(tag)/'check'
    folder.mkdir()
    subprocess.run(['rustc','--edition','2021','-O','-C','codegen-units=1','-C','llvm-args=-align-all-functions=6','--extern',f'bismuth={tag}/libbismuth.rlib','checkreuse.rs','-o',folder/'bench_openblas'],check=True)
print('nrhs,open,mass,ms,matvecs,restarts,residual,solution_err,tag,solution_sha256')
for n in (1,2,7,9,16):
    for tag in ('original','reuse'):
        lines=subprocess.check_output([f'{tag}/check/bench_openblas',str(n)],text=True).splitlines()
        assert len(lines)==2
        hashes=[]
        for line in lines:
            p=Path('reuse-'+line.split(',')[1]+'.bin')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            hashes.append(digest)
            print(line,tag,digest,sep=',',flush=True)
        if tag=='original':gold=hashes
        else:assert hashes==gold
