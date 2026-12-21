use super::*;

fn get(a: &[Cell], n: usize, i: usize, j: usize) -> Cell {
    if i >= j { a[i+j*n] } else { conj(a[j+i*n]) }
}

fn set(a: &mut [Cell], n: usize, i: usize, j: usize, v: Cell) {
    if i >= j { a[i+j*n] = v; } else { a[j+i*n] = conj(v); }
}

fn interchange(a: &mut [Cell], n: usize, k: usize, x: usize, y: usize) {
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
    set(a,n,x,y,conj(cross));
}

fn pivot(a: &[Cell], n: usize, k: usize) -> (usize, usize, bool) {
    let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
    let abs = |[r,i]: Cell| r.abs() + i.abs();
    let akk = a[k+k*n][0].abs();
    let (mut imax, mut colmax) = (k, 0.0);
    for i in k+1..n {
        let value = abs(a[i+k*n]);
        if value > colmax { (imax, colmax) = (i,value); }
    }
    if akk.is_nan() || akk.max(colmax) == 0.0 { return (k,1,true) }
    if akk >= alpha*colmax { return (k,1,false) }
    let rowmax = (k..n).filter(|&j| j != imax).map(|j| abs(get(a,n,imax,j))).fold(0.0, f64::max);
    if akk >= (alpha*colmax)*(colmax/rowmax) { (k,1,false) }
    else if a[imax+imax*n][0].abs() >= alpha*rowmax { (imax,1,false) }
    else { (imax,2,false) }
}

pub(crate) fn factor(n: usize, up: Uplo, a: &mut [Cell], ipiv: &mut [isize]) -> Result<(), usize> {
    let mut status = Ok(());
    let mut k = 0;
    while k < n {
        let (p, width, singular) = pivot(a,n,k);
        let code = (index(n,up,p)+1) as isize;
        if singular {
            if status.is_ok() { status = Err(index(n,up,k)+1); }
            ipiv[index(n,up,k)] = code;
            k += 1;
            continue;
        }
        interchange(a,n,k,k+width-1,p);
        let d0 = a[k+k*n][0];
        let second = (width == 2).then(|| (a[k+1+k*n], a[k+1+(k+1)*n][0]));
        // Consume one raw column of W = L D at a time: its updated L row
        // supplies a rank-1/2 trailing update, and then replaces W in storage.
        for j in k+width..n {
            let w0 = a[j+k*n];
            let [l0,l1] = if let Some((b,d1)) = second { block(d0,b,d1,[w0,a[j+(k+1)*n]],false) }
                else { [w0.map(|x| x/d0), [0.0;2]] };
            for i in j..n {
                let mut value = sub(a[i+j*n], mul(a[i+k*n],conj(l0)));
                if width == 2 { value = sub(value, mul(a[i+(k+1)*n],conj(l1))); }
                if i == j { value[1] = 0.0; }
                a[i+j*n] = value;
            }
            a[j+k*n] = l0;
            if width == 2 { a[j+(k+1)*n] = l1; }
        }
        for i in k..k+width { ipiv[index(n,up,i)] = if width == 2 { -code } else { code }; }
        k += width;
    }
    status
}
