use super::given;

fn ratio(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if a == 0.0 || b == 0.0 { return 0.0 }
    let (p, q) = (a*b, c*d);
    if p.is_normal() && q.is_normal() { return p/q }
    let r = (a/c) * (b/d);
    if r.is_normal() { return r }
    let magnitude = ((a.abs().log2() - c.abs().log2()) + (b.abs().log2() - d.abs().log2())).exp2();
    let negative = a.is_sign_negative() ^ b.is_sign_negative() ^ c.is_sign_negative() ^ d.is_sign_negative();
    if negative { -magnitude } else { magnitude }
}

fn modified(mut d1: f64, mut d2: f64, mut x: f64, y: f64) -> ([f64; 3], [f64; 5]) {
    const GAM: f64 = 4096.0;
    const GAM2: f64 = GAM * GAM;
    let invalid = ([0.0; 3], [-1.0, 0.0, 0.0, 0.0, 0.0]);
    if d1 < 0.0 || ![d1, d2, x, y].into_iter().all(f64::is_finite) { return invalid }
    if d2 == 0.0 || y == 0.0 { return ([d1, d2, x], [-2.0, 0.0, 0.0, 0.0, 0.0]) }
    let (q1, q2) = (d1*x*x, d2*y*y);
    // Compare scaled weighted magnitudes if directly forming the squares loses their range.
    let first = if q1.is_normal() && q2.is_normal() { q1.abs() > q2.abs() }
        else { d1.log2() + 2.0*x.abs().log2() > d2.abs().log2() + 2.0*y.abs().log2() };
    let (mut flag, mut h) = if first {
        let (h21, h12) = (-y/x, ratio(d2,y,d1,x));
        let u = 1.0 - h12*h21;
        if u <= 0.0 || !u.is_finite() { return invalid }
        d1 /= u;
        d2 /= u;
        x *= u;
        (0.0, [1.0, h21, h12, 1.0])
    } else {
        if d2 < 0.0 { return invalid }
        let (h11, h22) = (ratio(d1,x,d2,y), x/y);
        let u = 1.0 + h11*h22;
        (d1, d2, x) = (d2/u, d1/u, y*u);
        (1.0, [h11, -1.0, 1.0, h22])
    };
    // Rescale each row independently. Multiplying it by GAM divides the
    // corresponding weight by GAM², leaving the weighted transform unchanged.
    for (i, d) in [&mut d1, &mut d2].into_iter().enumerate() {
        while *d != 0.0 && d.is_finite() && (d.abs() <= 1.0/GAM2 || d.abs() >= GAM2) {
            flag = -1.0;
            let factor = if d.abs() <= 1.0/GAM2 { 1.0/GAM } else { GAM };
            *d /= factor*factor;
            if i == 0 { x *= factor; }
            h[i] *= factor;
            h[i+2] *= factor;
        }
    }
    ([d1, d2, x], [flag, h[0], h[1], h[2], h[3]])
}

macro_rules! rotmg {
    ($cb:ident, $f:ident, $t:ty) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(d1: *mut $t, d2: *mut $t, x: *mut $t, y: $t, p: *mut $t) {
            if ![d1, d2, x].into_iter().all(|p| given(p)) || p.is_null() { return }
            // SAFETY: initialized d1/d2/x and a writable five-element P per the ABI.
            unsafe {
                let (values, params) = modified(f64::from(*d1), f64::from(*d2), f64::from(*x), f64::from(y));
                let flag = params[0];
                p.write_unaligned(flag as $t);
                if flag == -2.0 { return }
                for (p, v) in [d1, d2, x].into_iter().zip(values) { p.write_unaligned(v as $t) }
                for i in match flag {
                    f if f < 0.0 => &[1, 2, 3, 4][..], 0.0 => &[2, 3], _ => &[1, 4],
                } { p.add(*i).write_unaligned(params[*i] as $t); }
            }
        }
        #[no_mangle] pub unsafe extern "C" fn $f(d1: *mut $t, d2: *mut $t, x: *mut $t, y: *const $t, p: *mut $t) {
            if !given(y) { return }
            // SAFETY: the initialized Fortran scalar y is forwarded by value to CBLAS.
            unsafe { $cb(d1, d2, x, *y, p) };
        }
    };
}
rotmg!(cblas_srotmg, srotmg_, f32);
rotmg!(cblas_drotmg, drotmg_, f64);
