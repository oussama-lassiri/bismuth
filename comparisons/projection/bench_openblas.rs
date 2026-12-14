//! Single-slice complex V^H X for the projection stage. One engine per binary.
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

#[cfg(vendor)]
extern "C" {
    fn cblas_zgemm(layout:i32, ta:i32, tb:i32, m:i32, n:i32, k:i32, alpha:*const f64,
        a:*const f64, lda:i32, b:*const f64, ldb:i32, beta:*const f64, c:*mut f64, ldc:i32);
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (m,k) = match args.len() {
        3 => (200usize, 24usize.pow(3)*3),
        5 => (args[3].parse().unwrap(),args[4].parse().unwrap()),
        _ => panic!("width input output [m k]"),
    };
    assert!((1..=2048).contains(&m) && (1..=65536).contains(&k));
    let n: usize = args[0].parse().unwrap();
    assert!(matches!(n,1..=5|64));
    let mut file = BufReader::new(std::fs::File::open(&args[1]).unwrap());
    let mut read = |len| (0..len).map(|_| {
        [0.;2].map(|_| {
            let mut bytes = [0;8];
            file.read_exact(&mut bytes).unwrap();
            f64::from_le_bytes(bytes)
        })
    }).collect::<Vec<_>>();
    let (a,b) = (read(k*m),read(k*n));
    let mut c = vec![[0f64;2];m*n];
    let mut first = Vec::new();
    for i in 0..4 {
        c.fill([f64::NAN;2]);
        let start = Instant::now();
        #[cfg(not(vendor))]
        bismuth::complex::zgemm(bismuth::Layout::ColMajor, bismuth::complex::CTranspose::ConjTrans,
            bismuth::complex::CTranspose::NoTrans, m,n,k,[1.,0.],&a,k,&b,k,[0.;2],&mut c,m);
        #[cfg(vendor)]
        // SAFETY: bounded LP64 sizes, full column-major complex matrices, disjoint C.
        unsafe {
            cblas_zgemm(102,113,111,m as i32,n as i32,k as i32,[1.,0.].as_ptr(),
                a.as_ptr().cast(),k as i32,b.as_ptr().cast(),k as i32,[0.,0.].as_ptr(),
                c.as_mut_ptr().cast(),m as i32);
        }
        let ms=start.elapsed().as_secs_f64()*1000.;
        assert!(c.as_flattened().iter().all(|v| v.is_finite()));
        if i==0 {first.clone_from(&c)} else {assert_eq!(first,c)}
        let status=std::fs::read_to_string("/proc/self/status").unwrap();
        let kib=status.lines().find(|l| l.starts_with("VmHWM:")).unwrap().split_whitespace().nth(1).unwrap();
        println!("{i},{ms:.6},{kib}");
    }
    let mut f=BufWriter::new(std::fs::File::create_new(&args[2]).unwrap());
    for x in c.as_flattened() {f.write_all(&x.to_le_bytes()).unwrap();}
    f.flush().unwrap();
}
