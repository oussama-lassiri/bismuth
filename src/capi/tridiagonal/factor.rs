use super::*;

macro_rules! gttrf {
    ($abi:ident, $t:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $abi(n: *const BlasInt, dl: *mut $t, d: *mut $t, du: *mut $t, du2: *mut $t, ipiv: *mut BlasInt, info: *mut BlasInt) {
            // SAFETY: caller supplies readable dimension and writable status references.
            unsafe { status(const { routine(stringify!($abi)) }, info, || {
                if !given(n) { return Err(-1) }
                let n = usize::try_from(n.read()).map_err(|_| -1)?;
                let (off, second) = (n.saturating_sub(1), n.saturating_sub(2));
                check_distinct(&[Span::new(dl, off, -2)?, Span::new(d, n, -3)?, Span::new(du, off, -4)?,
                    Span::new(du2, second, -5)?, Span::new(ipiv, n, -6)?])?;
                let mut piv = vec![0; n];
                // Initialize possibly uninitialized output before handing it to the safe kernel.
                if second != 0 { du2.cast::<u8>().write_bytes(0, second * size_of::<$t>()) }
                let result = $func(n, vector_mut(dl, off).slice(), vector_mut(d, n).slice(), vector_mut(du, off).slice(), vector_mut(du2, second).slice(), &mut piv);
                wr_piv(ipiv, &piv);
                Ok(result.map_or_else(|j| (j + 1) as BlasInt, |()| 0))
            }) };
        }
    };
}

gttrf!(sgttrf_, f32, sgttrf);
gttrf!(dgttrf_, f64, dgttrf);
gttrf!(cgttrf_, [f32; 2], cgttrf);
gttrf!(zgttrf_, [f64; 2], zgttrf);
