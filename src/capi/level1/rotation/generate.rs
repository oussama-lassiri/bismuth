use super::given;

fn normalized(x: f64, scale: f64) -> f64 {
    if scale.is_infinite() { if x.is_infinite() { 1.0_f64.copysign(x) } else { 0.0_f64.copysign(x) } }
    else { x / scale }
}

fn real(a: f64, b: f64) -> (f64, f64, f64, f64) {
    if b == 0.0 { return (a, 0.0, 1.0, 0.0) }
    if a == 0.0 { return (b, 1.0, 0.0, 1.0) }
    let a_larger = a.abs() > b.abs();
    let scale = a.abs().max(b.abs());
    let (x, y) = (normalized(a, scale), normalized(b, scale));
    let norm = x.hypot(y).copysign(if a_larger { a } else { b });
    let (c, s) = (x / norm, y / norm);
    let z = if a_larger { s } else if c != 0.0 { c.recip() } else { 1.0 };
    (scale * norm, z, c, s)
}

fn complex(a: [f64; 2], b: [f64; 2]) -> ([f64; 2], f64, [f64; 2]) {
    if b == [0.0; 2] { return (a, 1.0, [0.0; 2]) }
    if a.into_iter().chain(b).any(f64::is_nan) { return ([f64::NAN; 2], f64::NAN, [f64::NAN; 2]) }
    let f = a[0].abs().max(a[1].abs());
    let g = b[0].abs().max(b[1].abs());
    let [br, bi] = b.map(|x| normalized(x, g));
    let bnorm = br.hypot(bi);
    if f == 0.0 {
        return ([g * bnorm, 0.0], 0.0, [br / bnorm, -bi / bnorm]);
    }
    let [ar, ai] = a.map(|x| normalized(x, f));
    let anorm = ar.hypot(ai);
    let m = f.max(g);
    let fs = normalized(f, m) * anorm;
    let gs = normalized(g, m);
    let norm = fs.hypot(gs * bnorm);
    let c = fs / norm;
    let (pr, pi) = (ar / anorm, ai / anorm);
    let weight = gs / norm;
    let s = [(pr * br + pi * bi) * weight, (pi * br - pr * bi) * weight];
    let r = a.map(|x| {
        if x == 0.0 { x } else if c >= f64::MIN_POSITIVE && x.is_finite() { x / c }
        else { ((normalized(x, f) / anorm) * norm) * m }
    });
    (r, c, s)
}

macro_rules! real_rotg {
    ($cb:ident, $f:ident, $t:ty) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(a: *mut $t, b: *mut $t, c: *mut $t, s: *mut $t) {
            if ![a, b, c, s].into_iter().all(|p| given(p)) { return }
            // SAFETY: ABI caller provides initialized a/b and writable scalar outputs.
            unsafe {
                let (r, z, cos, sin) = real(f64::from(a.read_unaligned()), f64::from(b.read_unaligned()));
                a.write_unaligned(r as $t); b.write_unaligned(z as $t); c.write_unaligned(cos as $t); s.write_unaligned(sin as $t);
            }
        }
        #[no_mangle] pub unsafe extern "C" fn $f(a: *mut $t, b: *mut $t, c: *mut $t, s: *mut $t) {
            // SAFETY: the CBLAS and Fortran scalar contracts are identical.
            unsafe { $cb(a, b, c, s) };
        }
    };
}
macro_rules! complex_rotg {
    ($cb:ident, $f:ident, $t:ty) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(a: *mut [$t; 2], b: *const [$t; 2], c: *mut $t, s: *mut [$t; 2]) {
            if !given(a) || !given(b) || !given(c) || !given(s) { return }
            // SAFETY: ABI caller provides initialized complex inputs and writable a/c/s.
            unsafe {
                let (r, cos, sin) = complex(a.read_unaligned().map(f64::from), b.read_unaligned().map(f64::from));
                a.write_unaligned(r.map(|x| x as $t)); c.write_unaligned(cos as $t); s.write_unaligned(sin.map(|x| x as $t));
            }
        }
        #[no_mangle] pub unsafe extern "C" fn $f(a: *mut [$t; 2], b: *const [$t; 2], c: *mut $t, s: *mut [$t; 2]) {
            // SAFETY: the CBLAS and Fortran scalar contracts are identical.
            unsafe { $cb(a, b, c, s) };
        }
    };
}
real_rotg!(cblas_srotg, srotg_, f32);
real_rotg!(cblas_drotg, drotg_, f64);
complex_rotg!(cblas_crotg, crotg_, f32);
complex_rotg!(cblas_zrotg, zrotg_, f64);
