use super::*;

macro_rules! gbtrs {
    ($abi:ident, $t:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $abi(
            trans: *const c_char, n: *const BlasInt, kl: *const BlasInt, ku: *const BlasInt, nrhs: *const BlasInt,
            ab: *const $t, ldab: *const BlasInt, ipiv: *const BlasInt, b: *mut $t, ldb: *const BlasInt, info: *mut BlasInt,
        ) {
            // SAFETY: caller supplies readable factor band and initialized, writable live RHS cells.
            unsafe { status(const { routine(stringify!($abi)) }, info, || {
                let t = f_tr(rd_ch(trans)).and_then(ctrans).ok_or(-1)?;
                let (n, kl, ku, nrhs) = (dimension(n, -2)?, dimension(kl, -3)?, dimension(ku, -4)?, dimension(nrhs, -5)?);
                let storage = Storage::new::<$t>(n, n, kl, ku, ldab, -7)?;
                let ldb = rhs::<$t>(n, nrhs, ldb, -10)?;
                if n == 0 || nrhs == 0 { return Ok(0) }
                let bspan = Span::new(b, dims(Layout::ColMajor, n, nrhs, ldb), -9)?;
                Span::new(ab, storage.span, -6)?.disjoint(bspan)?;
                Span::new(ipiv, n, -8)?.disjoint(bspan)?;
                let piv = rd_piv(ipiv, n).ok_or(-8)?;
                if !piv.iter().enumerate().all(|(j, &p)| p - j <= kl) { return Err(-8) }
                let copy = storage.load(ab, true);
                let mut b = ColMut::new(b, None, n, nrhs, ldb, false);
                $func(t, n, kl, ku, nrhs, &copy, storage.height, &piv, b.slice(), n);
                Ok(0)
            }) };
        }
    };
}

macro_rules! gbsv {
    ($abi:ident, $t:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $abi(
            n: *const BlasInt, kl: *const BlasInt, ku: *const BlasInt, nrhs: *const BlasInt,
            ab: *mut $t, ldab: *const BlasInt, ipiv: *mut BlasInt, b: *mut $t, ldb: *const BlasInt, info: *mut BlasInt,
        ) {
            // SAFETY: mutable arguments refer only to live cells; overlap is rejected before use.
            unsafe { status(const { routine(stringify!($abi)) }, info, || {
                let (n, kl, ku, nrhs) = (dimension(n, -1)?, dimension(kl, -2)?, dimension(ku, -3)?, dimension(nrhs, -4)?);
                let storage = Storage::new::<$t>(n, n, kl, ku, ldab, -6)?;
                let ldb = rhs::<$t>(n, nrhs, ldb, -9)?;
                if n == 0 { return Ok(0) }
                check_distinct(&[Span::new(ab, storage.span, -5)?, Span::new(ipiv, n, -7)?,
                    Span::new(b, dims(Layout::ColMajor, n, nrhs, ldb), -8)?])?;
                let mut copy = storage.load(ab, false);
                let mut piv = vec![0; n];
                let mut work = (nrhs != 0).then(|| ColMut::new(b, None, n, nrhs, ldb, false));
                let b = work.as_mut().map_or_else(|| &mut [][..], ColMut::slice);
                let result = $func(n, kl, ku, nrhs, &mut copy, storage.height, &mut piv, b, n);
                storage.store(ab, &copy);
                wr_piv(ipiv, &piv);
                Ok(result.map_or_else(|j| (j + 1) as BlasInt, |()| 0))
            }) };
        }
    };
}

gbtrs!(sgbtrs_, f32, sgbtrs);
gbtrs!(dgbtrs_, f64, dgbtrs);
gbtrs!(cgbtrs_, [f32; 2], cgbtrs);
gbtrs!(zgbtrs_, [f64; 2], zgbtrs);
gbsv!(sgbsv_, f32, sgbsv);
gbsv!(dgbsv_, f64, dgbsv);
gbsv!(cgbsv_, [f32; 2], cgbsv);
gbsv!(zgbsv_, [f64; 2], zgbsv);
