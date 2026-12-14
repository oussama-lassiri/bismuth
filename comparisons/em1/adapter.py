"""Instrument the upstream harness for result capture and regenerate the size control."""
from pathlib import Path
src=Path('src/bin/bench_knechtli_em1.rs').read_text()
import hashlib
assert hashlib.sha256(src.encode()).hexdigest()=='d8a5cb44986cf893973852d230b9f57ad92840454653e33fe0827ff4aad30dca'
gen=src[src.index('        let (ng, hg)'):src.index('        println!("RESULT what=prep gen1300')]
src=src.replace('fn main() {','''fn gen(a:&Args) {
    let out=data_dir(a).join("s3_nev200");
    std::fs::create_dir_all(&out).unwrap();
'''+gen+''' }
fn main() {''').replace('match sub.as_str() {','match sub.as_str() {\n        "gen" => gen(&a),')
src=src.replace('    let hwm = vmhwm_mib();\n    let mut tv', '''    let hwm = vmhwm_mib();
    let results: Vec<Z> = outs.iter().flatten().copied().collect();
    assert!(results.iter().flatten().all(|v| v.is_finite()));
    write_bin(Path::new(&a.s("capture")), &results);
    let mut tv''')
assert 'a.s("capture")' in src
Path('../verify/bench_openblas.rs').write_text(src)
