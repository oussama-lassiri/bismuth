use super::*;

fn rhs<T>(n: BlasInt, nrhs: BlasInt, ldb: BlasInt, arg: BlasInt) -> Result<(usize, usize, usize), BlasInt> {
    if ldb < n.max(1) { return Err(arg) }
    let [Ok(n), Ok(nrhs), Ok(ldb)] = [n, nrhs, ldb].map(usize::try_from) else { return Err(arg) };
    if !valid_extent::<T>(n, nrhs, ldb) { return Err(arg) }
    Ok((n, nrhs, ldb))
}

macro_rules! gttrs {
    ($abi:ident, $t:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $abi(
            trans: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, dl: *const $t, d: *const $t, du: *const $t,
            du2: *const $t, ipiv: *const BlasInt, b: *mut $t, ldb: *const BlasInt, info: *mut BlasInt,
        ) {
            // SAFETY: ABI caller provides scalar pointers; slices are limited to validated live elements below.
            unsafe { status(const { routine(stringify!($abi)) }, info, || {
                let t = f_tr(rd_ch(trans)).and_then(ctrans).ok_or(-1)?;
                if !given(n) || *n < 0 { return Err(-2) }
                if !given(nrhs) || *nrhs < 0 { return Err(-3) }
                if !given(ldb) { return Err(-10) }
                let (n, nrhs, ldb) = rhs::<$t>(*n, *nrhs, *ldb, -10)?;
                if n == 0 || nrhs == 0 { return Ok(0) }
                let (off, second) = (n - 1, n.saturating_sub(2));
                let bspan = Span::new(b, dims(Layout::ColMajor, n, nrhs, ldb), -9)?;
                for factor in [Span::new(dl, off, -4)?, Span::new(d, n, -5)?, Span::new(du, off, -6)?,
                    Span::new(du2, second, -7)?, Span::new(ipiv, n, -8)?] {
                    factor.disjoint(bspan)?;
                }
                let piv = rd_piv(ipiv, n).ok_or(-8)?;
                if !piv.iter().enumerate().all(|(i, &p)| p <= i + 1) { return Err(-8) }
                let mut work = ColMut::new(b, None, n, nrhs, ldb, false);
                $func(t, n, nrhs, &vector(dl, off), &vector(d, n), &vector(du, off), &vector(du2, second), &piv, work.slice(), n);
                Ok(0)
            }) };
        }
    };
}

macro_rules! gtsv {
    ($abi:ident, $t:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $abi(
            n: *const BlasInt, nrhs: *const BlasInt, dl: *mut $t, d: *mut $t, du: *mut $t,
            b: *mut $t, ldb: *const BlasInt, info: *mut BlasInt,
        ) {
            // SAFETY: ABI caller provides scalar pointers; mutable operand overlap is rejected before slicing.
            unsafe { status(const { routine(stringify!($abi)) }, info, || {
                if !given(n) || *n < 0 { return Err(-1) }
                if !given(nrhs) || *nrhs < 0 { return Err(-2) }
                if !given(ldb) { return Err(-7) }
                let (n, nrhs, ldb) = rhs::<$t>(*n, *nrhs, *ldb, -7)?;
                if n == 0 { return Ok(0) }
                let off = n - 1;
                check_distinct(&[Span::new(dl, off, -3)?, Span::new(d, n, -4)?, Span::new(du, off, -5)?,
                    Span::new(b, dims(Layout::ColMajor, n, nrhs, ldb), -6)?])?;
                let mut work = (nrhs != 0).then(|| ColMut::new(b, None, n, nrhs, ldb, false));
                let b = work.as_mut().map_or_else(|| &mut [][..], ColMut::slice);
                let result = $func(n, nrhs, vector_mut(dl, off).slice(), vector_mut(d, n).slice(), vector_mut(du, off).slice(), b, n);
                Ok(result.map_or_else(|j| (j + 1) as BlasInt, |()| 0))
            }) };
        }
    };
}

gttrs!(sgttrs_, f32, sgttrs);
gttrs!(dgttrs_, f64, dgttrs);
gttrs!(cgttrs_, [f32; 2], cgttrs);
gttrs!(zgttrs_, [f64; 2], zgttrs);
gtsv!(sgtsv_, f32, sgtsv);
gtsv!(dgtsv_, f64, dgtsv);
gtsv!(cgtsv_, [f32; 2], cgtsv);
gtsv!(zgtsv_, [f64; 2], zgtsv);
