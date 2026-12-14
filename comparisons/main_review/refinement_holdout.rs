fn pow2(e: i32) -> f64 {
    f64::from_bits(if e >= -1022 { ((e + 1023) as u64) << 52 } else { 1 << (1074 + e) })
}

fn main() {
    let mut cases = 0;
    let mut rejected = 0;
    let mut lost = 0;
    let mut bad = 0;
    let mut worst = 0f64;
    for (n, sign) in [1, 3, 17, 66, 131].into_iter().zip([1., -1., 1., -1., 1.]) {
        let diagonal = |i| pow2((i % 7) as i32 - 3);
        let off = sign * pow2(-5);
        let mut a = vec![0.; n*n];
        for i in 0..n {
            a[i*(n+1)] = diagonal(i);
            if i+1<n {
                a[i*(n+1)+1] = off;
            }
        }
        for tiny in [-1060, -1030, -900, -166, -70, -5] {
            for exponents in [[0, tiny, 500], [500, 0, tiny], [tiny, 500, 0]] {
                let mut rhs = vec![0.; n*4];
                let mut reference = vec![0.; n*4];
                for (j, e) in exponents.into_iter().enumerate() {
                    for i in 0..n {
                        let k = j*n+i;
                        reference[k] = pow2(e) * (1+(3*i+2*j)%5) as f64;
                        rhs[k] = diagonal(i)*reference[k] + if i != 0 { off*reference[k-1] } else { 0. };
                    }
                }
                cases += 1;
                let Ok((got, outer, _)) = bismuth::solve_f64_ir(n, 4, &a, &rhs) else {
                    rejected += 1;
                    continue;
                };
                assert!(outer.is_finite() && got.iter().all(|v| v.is_finite()));
                let mut case_worst = 0f64;
                for (x,y) in got.iter().zip(&reference) {
                    if *y == 0. {
                        assert_eq!(*x, 0.);
                    } else {
                        case_worst = case_worst.max(((x-y)/y).abs());
                    }
                }
                lost += (case_worst >= 1.) as usize;
                bad += (case_worst > 1e-12) as usize;
                worst = worst.max(case_worst);
            }
        }
    }
    println!("cases={cases} rejected={rejected} lost={lost} bad={bad} worst={worst:.16e}");
}
