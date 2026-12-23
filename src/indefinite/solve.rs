use super::*;
use crate::number::{axpy, less_dot};

pub(crate) fn solve<W: Number>(n: usize, up: Uplo, a: &[W], ipiv: &[isize], b: &mut [W]) -> Result<(), usize> {
    if n == 0 { return Ok(()) }
    let mut steps = Vec::new();
    let mut k = 0;
    while k < n {
        let old = index(n,up,k);
        let code = ipiv[old];
        let abs = code.unsigned_abs();
        if abs == 0 || abs > n { return Err(old+1) }
        let p = index(n,up,abs-1);
        let width = if code < 0 { 2 } else { 1 };
        let next = k + width;
        if next > n || p < next-1 || (width == 2 && ipiv[index(n,up,k+1)] != code) { return Err(old+1) }
        let d0 = a[k+k*n].pair()[0];
        let second = (width == 2).then(|| (a[k+1+k*n], a[k+1+(k+1)*n].pair()[0]));
        if let Some((off,d1)) = second {
            let (_, _, _, _, det) = scaled_block(d0,off,d1);
            if det == 0.0 || !det.is_finite() { return Err(old+1) }
        } else if d0 == 0.0 || !d0.is_finite() {
            return Err(old+1);
        }
        steps.push((k,next,p,d0,second));
        k = next;
    }
    for rhs in b.chunks_mut(n) {
        for &(k,next,p,d0,second) in &steps {
            rhs.swap(next-1,p);
            let x0 = rhs[k];
            if let Some((off,d1)) = second {
                let x1 = rhs[k+1];
                axpy(x0.neg(), &a[k*n+next..(k+1)*n], &mut rhs[next..]);
                axpy(x1.neg(), &a[(k+1)*n+next..(k+2)*n], &mut rhs[next..]);
                [rhs[k],rhs[k+1]] = block(d0,off,d1,[x0,x1],true);
            } else {
                axpy(x0.neg(), &a[k*n+next..(k+1)*n], &mut rhs[next..]);
                rhs[k] = x0.map(|x| x/d0);
            }
        }
        for &(k,next,p,_,_) in steps.iter().rev() {
            for j in k..next {
                rhs[j] = less_dot(rhs[j], &a[j*n+next..(j+1)*n], &rhs[next..]);
            }
            rhs.swap(next-1,p);
        }
    }
    Ok(())
}
