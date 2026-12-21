use super::*;

macro_rules! gbtrf {
    ($abi:ident, $t:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $abi(m: *const BlasInt, n: *const BlasInt, kl: *const BlasInt, ku: *const BlasInt,
            ab: *mut $t, ldab: *const BlasInt, ipiv: *mut BlasInt, info: *mut BlasInt,
        ) {
            // SAFETY: scalar pointers and all live cells are provided by the ABI caller.
            unsafe { status(const { routine(stringify!($abi)) }, info, || {
                let (m, n, kl, ku) = (dimension(m, -1)?, dimension(n, -2)?, dimension(kl, -3)?, dimension(ku, -4)?);
                let storage = Storage::new::<$t>(m, n, kl, ku, ldab, -6)?;
                if m == 0 || n == 0 { return Ok(0) }
                let len = m.min(n);
                let a = Span::new(ab, storage.span, -5)?;
                a.disjoint(Span::new(ipiv, len, -7)?)?;
                let mut copy = storage.load(ab, false);
                let mut piv = vec![0; len];
                let result = $func(m, n, kl, ku, &mut copy, storage.height, &mut piv);
                storage.store(ab, &copy);
                wr_piv(ipiv, &piv);
                Ok(result.map_or_else(|j| (j + 1) as BlasInt, |()| 0))
            }) };
        }
    };
}

gbtrf!(sgbtrf_, f32, sgbtrf);
gbtrf!(dgbtrf_, f64, dgbtrf);
gbtrf!(cgbtrf_, [f32; 2], cgbtrf);
gbtrf!(zgbtrf_, [f64; 2], zgbtrf);
