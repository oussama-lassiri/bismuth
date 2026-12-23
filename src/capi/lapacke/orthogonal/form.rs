use super::*;

macro_rules! orth_form {
    ($entry:ident, $work_entry:ident, $t:ty, $lq:expr, $nan:expr, $form:ident) => {
        orth_entry!($entry, $work_entry, |high, layout, m: BlasInt, n: BlasInt, k: BlasInt,
                    a: *mut $t, lda: BlasInt, tau: *const $t; work, lwork: $t| {
            let layout = checked_layout(layout)?;
            nonnegative(&[(m, -2), (n, -3), (k, -4)])?;
            if ($lq && m > n) || (!$lq && n > m) { return Err(-3) }
            if k > m.min(n) { return Err(-4) }
            let a = Matrix::new(a, layout, (m, n), lda, -6)?;
            let need = (if $lq { m } else { n }).max(1);
            let (_work, work, lwork) = prepare_work(high, need, work, lwork, -9)?;
            let mut info = 0;
            // SAFETY: operands follow LAPACKE ABI; outside the reflector tails, A is output-only.
            unsafe {
                if lwork == -1 {
                    $form(&m, &n, &k, a.p, &a.col_ld(), tau, work, &lwork, &mut info);
                    return Ok(shifted(info));
                }
                a.require_storage()?;
                if k > 0 && tau.is_null() { return Err(-7) }
                let check = high && nan_check();
                let is_nan: fn($t) -> bool = $nan;
                let row = layout == Layout::RowMajor;
                let klen = k as usize;
                let mut copy = if row { zeros(a.m * a.n, TRANSPOSE_MEMORY_ERROR)? } else { Vec::new() };
                if row || check {
                    for j in 0..a.n {
                        let rows = if $lq { 0..j.min(klen) } else if j < klen { j + 1..a.m } else { 0..0 };
                        for i in rows {
                            let cell = a.read(i, j, None);
                            if check && is_nan(cell) { return Err(UNREPORTED - 5) }
                            if row { copy[j * a.m + i] = cell; }
                        }
                    }
                }
                if check && (0..klen).any(|j| is_nan(tau.add(j).read_unaligned())) { return Err(UNREPORTED - 7) }
                let ptr = if row { copy.as_mut_ptr() } else { a.p };
                $form(&m, &n, &k, ptr, &a.col_ld(), tau, work, &lwork, &mut info);
                if info == 0 { a.store(&copy, None, None); }
            }
            Ok(shifted(info))
        });
    };
}

orth_form!(LAPACKE_sorgqr, LAPACKE_sorgqr_work, f32, false, f32::is_nan, sorgqr_);
orth_form!(LAPACKE_dorgqr, LAPACKE_dorgqr_work, f64, false, f64::is_nan, dorgqr_);
orth_form!(LAPACKE_cungqr, LAPACKE_cungqr_work, [f32; 2], false, |z| z[0].is_nan() || z[1].is_nan(), cungqr_);
orth_form!(LAPACKE_zungqr, LAPACKE_zungqr_work, [f64; 2], false, |z| z[0].is_nan() || z[1].is_nan(), zungqr_);
orth_form!(LAPACKE_sorglq, LAPACKE_sorglq_work, f32, true, f32::is_nan, sorglq_);
orth_form!(LAPACKE_dorglq, LAPACKE_dorglq_work, f64, true, f64::is_nan, dorglq_);
orth_form!(LAPACKE_cunglq, LAPACKE_cunglq_work, [f32; 2], true, |z| z[0].is_nan() || z[1].is_nan(), cunglq_);
orth_form!(LAPACKE_zunglq, LAPACKE_zunglq_work, [f64; 2], true, |z| z[0].is_nan() || z[1].is_nan(), zunglq_);
