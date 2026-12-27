use super::*;
use crate::number::axpy;

fn get<W: Number>(a: &[W], n: usize, i: usize, j: usize) -> W {
    if i >= j { a[i+j*n] } else { a[j+i*n].conj() }
}

fn set<W: Number>(a: &mut [W], n: usize, i: usize, j: usize, v: W) {
    if i >= j { a[i+j*n] = v; } else { a[j+i*n] = v.conj(); }
}

fn interchange<W: Number>(a: &mut [W], n: usize, k: usize, x: usize, y: usize) {
    if x == y { return }
    for i in k..n {
        if i == x || i == y { continue }
        let u = get(a,n,i,x);
        let v = get(a,n,i,y);
        set(a,n,i,x,v);
        set(a,n,i,y,u);
    }
    a.swap(x+x*n,y+y*n);
    let cross = get(a,n,x,y);
    set(a,n,x,y,cross.conj());
}

fn pivot<W: Number>(a: &[W], n: usize, k: usize) -> (usize, usize, bool) {
    let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
    let abs = |x: W| { let [r,i] = x.pair(); r.abs() + i.abs() };
    let akk = a[k+k*n].pair()[0].abs();
    let (mut imax, mut colmax) = (k, 0.0);
    for i in k+1..n {
        let value = abs(a[i+k*n]);
        if value > colmax { (imax, colmax) = (i,value); }
    }
    if akk.is_nan() || akk.max(colmax) == 0.0 { return (k,1,true) }
    if akk >= alpha*colmax { return (k,1,false) }
    let rowmax = (k..n).filter(|&j| j != imax).map(|j| abs(get(a,n,imax,j))).fold(0.0, f64::max);
    if akk >= (alpha*colmax)*(colmax/rowmax) { (k,1,false) }
    else if a[imax+imax*n].pair()[0].abs() >= alpha*rowmax { (imax,1,false) }
    else { (imax,2,false) }
}

/// Whether a 1×1 or 2×2 pivot (entry below the diagonal and second diagonal entry) can be divided by.
pub(super) fn usable<W: Number>(d0: f64, second: Option<(W, f64)>) -> bool {
    match second {
        None => d0.is_finite() && d0 != 0.0,
        Some((b, d1)) => {
            let [re, im] = b.pair();
            [d0, d1, re, im].iter().all(|v| v.is_finite()) && { let det = scaled_block(d0,b,d1).4; det.is_finite() && det != 0.0 }
        }
    }
}

pub(crate) fn factor<W: Number>(n: usize, up: Uplo, a: &mut [W], ipiv: &mut [isize]) -> Result<(), usize> {
    let mut status = Ok(());
    let mut k = 0;
    while k < n {
        let (p, width, singular) = pivot(a,n,k);
        // The chosen block before the interchange. Infinite and NaN pivots would hide in the factor as zeros.
        let singular = singular || !(if width == 2 { usable(a[k+k*n].pair()[0], Some((a[p+k*n], a[p+p*n].pair()[0]))) } else { usable::<W>(a[p+p*n].pair()[0], None) });
        let p = if singular { k } else { p };
        let code = (index(n,up,p)+1) as isize;
        if singular {
            if status.is_ok() { status = Err(index(n,up,k)+1); }
            ipiv[index(n,up,k)] = code;
            k += 1;
            continue;
        }
        interchange(a,n,k,k+width-1,p);
        let d0 = a[k+k*n].pair()[0];
        let second = (width == 2).then(|| (a[k+1+k*n], a[k+1+(k+1)*n].pair()[0]));
        // Consume one raw column of W = L D at a time: its updated L row
        // supplies a rank-1/2 trailing update, and then replaces W in storage.
        for j in k+width..n {
            let w0 = a[j+k*n];
            let [l0,l1] = if let Some((b,d1)) = second { block(d0,b,d1,[w0,a[j+(k+1)*n]],false) }
                else { [w0.map(|x| x/d0), W::default()] };
            let (left, right) = a.split_at_mut(j*n);
            let column = &mut right[j..n];
            axpy(l0.conj().neg(), &left[k*n+j..(k+1)*n], column);
            if width == 2 { axpy(l1.conj().neg(), &left[(k+1)*n+j..(k+2)*n], column); }
            column[0] = column[0].real();
            a[j+k*n] = l0;
            if width == 2 { a[j+(k+1)*n] = l1; }
        }
        for i in k..k+width { ipiv[index(n,up,i)] = if width == 2 { -code } else { code }; }
        k += width;
    }
    status
}
