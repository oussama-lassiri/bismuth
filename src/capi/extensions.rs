use super::*;

mod geadd;
mod gemmt;
mod matcopy;

#[derive(Clone, Copy)]
struct Rect {
    layout: Layout,
    m: usize,
    n: usize,
    ld: usize,
}

impl Rect {
    fn new<T>(layout: Layout, m: usize, n: usize, ld: BlasInt) -> Option<Self> {
        let ld = usize::try_from(ld).ok()?;
        let (minor, major) = storage(layout, m, n);
        valid_extent::<T>(minor, major, ld).then_some(Self { layout, m, n, ld })
    }

    fn extent(self) -> usize { dims(self.layout, self.m, self.n, self.ld) }

    fn offset(self, i: usize, j: usize) -> usize {
        if self.layout == Layout::RowMajor { i * self.ld + j } else { j * self.ld + i }
    }

    /// # Safety
    /// The live cells are initialized at p, with the validated extent.
    unsafe fn pack<T: Copy>(self, p: *const T, t: bool, map: impl Fn(T) -> T) -> Vec<T> {
        let (m, n) = if t { (self.n, self.m) } else { (self.m, self.n) };
        let mut out = crate::gather(m * n, None);
        for j in 0..n {
            for i in 0..m {
                let (r, c) = if t { (j, i) } else { (i, j) };
                // SAFETY: accesses only live cells, including when transposed.
                out.push(map(unsafe { p.add(self.offset(r, c)).read_unaligned() }));
            }
        }
        out
    }
}

fn shape(m: BlasInt, n: BlasInt) -> Option<(usize, usize)> {
    Some((usize::try_from(m).ok()?, usize::try_from(n).ok()?))
}

fn transpose_flags(code: c_int) -> Option<(bool, bool)> {
    match code {
        111 => Some((false, false)),
        112 => Some((true, false)),
        113 => Some((true, true)),
        114 => Some((false, true)),
        _ => None,
    }
}

fn ext_trans(c: u8) -> Option<c_int> {
    match c {
        b'R' => Some(114),
        _ => f_tr(c),
    }
}

#[derive(Clone, Copy)]
struct Ops<T> {
    one: T,
    add: fn(T, T) -> T,
    mul: fn(T, T) -> T,
    conj: fn(T) -> T,
}

impl<T: Copy + Default + PartialEq> Ops<T> {
    fn scale(self, a: T, v: T) -> T {
        if a == self.one { v } else { (self.mul)(a, v) }
    }
}

const SINGLE: Ops<f32> = Ops { one: 1.0, add: |a, b| a + b, mul: |a, b| a * b, conj: |x| x };
const DOUBLE: Ops<f64> = Ops { one: 1.0, add: |a, b| a + b, mul: |a, b| a * b, conj: |x| x };

macro_rules! complex_ops {
    () => {
        Ops {
            one: [1.0, 0.0],
            add: |a, b| [a[0] + b[0], a[1] + b[1]],
            mul: |a, b| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]],
            conj: |[r, i]| [r, -i],
        }
    };
}

const CSINGLE: Ops<[f32; 2]> = complex_ops!();
const CDOUBLE: Ops<[f64; 2]> = complex_ops!();
