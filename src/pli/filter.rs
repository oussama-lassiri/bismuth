//! Median over a round window, exact for any radius.
//!
//! The window is that of PLImig: columns `-radius..radius` (without the last one), each reaching
//! `sqrt(radius² - column²)` rows up and down. For an even number of values the upper of the two middle ones is taken.
//!
//! No pixel sorts its window as a whole. Neighbouring columns of equal reach form a strip, and every strip belongs to the
//! windows of many pixels, so each is sorted once. Merging networks (K. E. Batcher, AFIPS 32, 1968) then join the strips
//! into two sorted lists `a` and `b`. The value of rank `k` in both together is the smallest of `max(a[i], b[k - i])`.
//! Comparisons that cannot change this value are left out. No step depends on the data, so 64 pixels go side by side.
use crate::iterative::each;

/// Pixels computed side by side.
const W: usize = 64;
/// Neighbouring pixels taken together where the window holds several classes.
const G: usize = 8;
/// Values are ordered as integers, which takes one instruction for the smaller and one for the larger of two.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Block([i32; W]);
/// Turns the bits of an f32 into an integer of the same order, and back.
#[inline(always)]
fn key(bits: i32) -> i32 { bits ^ (((bits >> 31) as u32) >> 1) as i32 }

/// Comparisons that leave the smaller value in the first place and the larger one in the second.
#[derive(Default)]
struct Network(Vec<(u16, u16)>);
impl Network {
    /// Merges two sorted lists of places and returns the places in sorted order.
    fn merge(&mut self, a: &[u16], b: &[u16]) -> Vec<u16> {
        if a.is_empty() || b.is_empty() { return [a, b].concat() }
        if a.len() + b.len() == 2 { self.0.push((a[0], b[0])); return vec![a[0], b[0]] }
        let half = |v: &[u16], from: usize| v.iter().skip(from).step_by(2).copied().collect::<Vec<_>>();
        let (even, odd) = (self.merge(&half(a, 0), &half(b, 0)), self.merge(&half(a, 1), &half(b, 1)));
        let mut out = vec![even[0]];
        for i in 0..odd.len().max(even.len() - 1) {
            match (odd.get(i), even.get(i + 1)) {
                (Some(&o), Some(&e)) => { self.0.push((o, e)); out.extend([o, e]) }
                (o, e) => out.extend(o.or(e)),
            }
        }
        out
    }
    fn sort(&mut self, v: &[u16]) -> Vec<u16> {
        if v.len() < 2 { return v.to_vec() }
        let (a, b) = v.split_at(v.len() / 2);
        let (a, b) = (self.sort(a), self.sort(b));
        self.merge(&a, &b)
    }
    /// Merges the two shortest lists until `left` are left, the longest first.
    fn join(&mut self, mut lists: Vec<Vec<u16>>, left: usize) -> Vec<Vec<u16>> {
        lists.sort_by_key(|l| core::cmp::Reverse(l.len()));
        while lists.len() > left {
            let (a, b) = (lists.pop().unwrap(), lists.pop().unwrap());
            lists.push(self.merge(&a, &b));
            lists.sort_by_key(|l| core::cmp::Reverse(l.len()));
        }
        lists
    }
    /// Drops comparisons that change none of the `needed` places, and marks the places the others read.
    fn prune(&mut self, needed: &mut [bool]) {
        let mut kept = Vec::new();
        for &(a, b) in self.0.iter().rev() {
            if needed[a as usize] || needed[b as usize] { needed[a as usize] = true; needed[b as usize] = true; kept.push((a, b)) }
        }
        kept.reverse();
        self.0 = kept;
    }
}

/// Neighbouring columns of equal reach, sorted together. `values` lists the places of the network in sorted order.
struct Strip { width: usize, reach: usize, net: Network, values: Vec<u16> }

/// The window and the comparisons for it.
struct Window {
    radius: usize,
    /// Column and row of every value.
    cells: Vec<(isize, isize)>,
    /// Position of the pixel itself in `cells`.
    middle: usize,
    strips: Vec<Strip>,
    /// Strip and last column of all parts of the window. Their sorted values follow each other in the final network.
    parts: Vec<(usize, isize)>,
    /// From the sorted parts to two sorted lists.
    sorted: (Network, Vec<Vec<u16>>),
    /// The same from the values in the order of `cells`.
    any: (Network, Vec<Vec<u16>>),
}
impl Window {
    fn new(radius: usize) -> Self {
        assert!((1..=50).contains(&radius), "bismuth::pli: a radius from 1 to 50 needed");
        let r = radius as isize;
        let reach = |x: isize| ((r * r - x * x) as f64).sqrt() as usize;
        let cells: Vec<_> = (-r..r).flat_map(|x| { let up = reach(x) as isize; (-up..=up).map(move |y| (x, y)) }).collect();
        let (mut strips, mut parts, mut lists) = (Vec::<Strip>::new(), Vec::new(), Vec::new());
        let (mut x, mut size) = (-r, 0u16);
        while x < r {
            let reach = reach(x);
            let width = (x..r).take_while(|&x| ((r * r - x * x) as f64).sqrt() as usize == reach).count();
            let at = strips.iter().position(|s| (s.width, s.reach) == (width, reach)).unwrap_or_else(|| {
                let (mut net, deep) = (Network::default(), 2 * reach as u16 + 1);
                let columns = (0..width as u16).map(|c| net.sort(&(c * deep..(c + 1) * deep).collect::<Vec<_>>())).collect();
                let values = net.join(columns, 1).remove(0);
                strips.push(Strip { width, reach, net, values });
                strips.len() - 1
            });
            let n = strips[at].values.len() as u16;
            lists.push((size..size + n).collect::<Vec<_>>());
            size += n;
            x += width as isize;
            parts.push((at, x - 1));
        }
        let finish = |mut net: Network, lists: Vec<Vec<u16>>| {
            let lists = net.join(lists, 2);
            let mut needed = vec![false; size.into()];
            for i in pairs(&lists, cells.len() / 2) { for (list, i) in lists.iter().zip([i, cells.len() / 2 + 1 - i]) { if i > 0 { needed[list[i - 1] as usize] = true } } }
            net.prune(&mut needed);
            (net, lists)
        };
        let mut any = Network::default();
        let columns = lists.iter().map(|l| any.sort(l)).collect();
        Self { radius, middle: cells.iter().position(|&c| c == (0, 0)).unwrap(), sorted: finish(Network::default(), lists.clone()), any: finish(any, columns), cells, strips, parts }
    }
}
/// How many of the `rank + 1` smallest values can come from the first list.
fn pairs(lists: &[Vec<u16>], rank: usize) -> core::ops::RangeInclusive<usize> { (rank + 1).saturating_sub(lists[1].len())..=lists[0].len().min(rank + 1) }

wide! {
/// Runs the comparisons on whole blocks. Place `p` is block `p * step + first`.
fn compare [] [] (net: &Network, v: &mut [Block], step: usize, first: usize) {
    for &(a, b) in &net.0 {
        let (a, b) = (a as usize * step + first, b as usize * step + first);
        let (head, tail) = v.split_at_mut(a.max(b));
        let (low, high) = if a < b { (&mut head[a], &mut tail[0]) } else { (&mut tail[0], &mut head[b]) };
        for (low, high) in low.0.iter_mut().zip(&mut high.0) {
            let (x, y) = (*low, *high);
            *low = x.min(y);
            *high = x.max(y);
        }
    }
} }
wide! {
/// The value of rank `rank` (from 0) in the two sorted lists together.
fn select [] [] (lists: &[Vec<u16>], rank: usize, v: &[Block]) -> Block {
    let none = &Block([i32::MIN; W]);
    let mut out = Block([i32::MAX; W]);
    for i in pairs(lists, rank) {
        let j = rank + 1 - i;
        let (x, y) = (if i > 0 { &v[lists[0][i - 1] as usize] } else { none }, if j > 0 { &v[lists[1][j - 1] as usize] } else { none });
        for ((out, &x), &y) in out.0.iter_mut().zip(&x.0).zip(&y.0) { *out = x.max(y).min(*out) }
    }
    out
} }
wide! {
/// Fills `v` with the windows' values for groups of `G` pixels from the columns `at`. Values of another class than the
/// pixel in the middle become very small or very large, in such numbers that the median of the others moves to the middle.
fn separate [] [] (window: &Window, rows: &[&[i32]], classes: &[&[u8]], at: &[usize; W / G], near: &mut [[u8; W]], v: &mut [Block]) {
    for ((&(x, y), near), v) in window.cells.iter().zip(&mut *near).zip(&mut *v) {
        let (rows, classes) = (rows[(window.radius as isize + y) as usize], classes[(window.radius as isize + y) as usize]);
        for ((near, v), &at) in near.chunks_exact_mut(G).zip(v.0.chunks_exact_mut(G)).zip(at) {
            let at = (at as isize + x) as usize;
            near.copy_from_slice(&classes[at..at + G]);
            v.copy_from_slice(&rows[at..at + G]);
        }
    }
    let own = near[window.middle];
    let mut low = [0u16; W];
    for near in &*near { for l in 0..W { low[l] += u16::from(near[l] == own[l]) } }
    for low in &mut low { *low = (window.cells.len() / 2) as u16 - *low / 2 }
    for (near, v) in near.iter().zip(v) { for l in 0..W {
        let (same, small) = (near[l] == own[l], low[l] > 0);
        v.0[l] = if same { v.0[l] } else if small { i32::MIN } else { i32::MAX };
        low[l] -= u16::from(!same && small);
    } }
} }

/// Blocks of strips the window of one block of pixels reaches into.
fn reached(radius: usize) -> usize { 1 + (2 * radius).div_ceil(W) }
wide! {
/// Copies the sorted parts of the windows for the block at `at` to `v`. `strips` keeps the sorted strips. With `follows`
/// they are those of the block before, whose last ones are the first of this one.
fn gather [] [] (window: &Window, rows: &[&[i32]], at: usize, follows: bool, strips: &mut [Vec<Block>], v: &mut [Block]) {
    let (blocks, radius) = (reached(window.radius), window.radius);
    for (strip, values) in window.strips.iter().zip(&mut *strips) {
        if follows { for v in values.chunks_mut(blocks) { for b in 1..blocks { v[b - 1] = v[b] } } }
        for b in if follows { blocks - 1 } else { 0 }..blocks {
            let mut to = values[b..].iter_mut().step_by(blocks);
            for back in (0..strip.width).rev() { for row in &rows[radius - strip.reach..=radius + strip.reach] {
                to.next().unwrap().0 = *row[at - radius + b * W - back..].first_chunk().unwrap();
            } }
            compare(&strip.net, values, blocks, b);
        }
    }
    let mut v = v.iter_mut();
    for &(strip, last) in &window.parts { for &p in &window.strips[strip].values {
        // SAFETY: a Block is W numbers without gaps, so `blocks` of them are blocks * W numbers.
        let line = unsafe { core::slice::from_raw_parts(strips[strip][p as usize * blocks..][..blocks].as_ptr().cast::<i32>(), blocks * W) };
        v.next().unwrap().0 = *line[(radius as isize + last) as usize..].first_chunk().unwrap();
    } }
} }

/// Columns added on both sides, enough for all blocks that windows and strips at the border reach into.
const SIDE: usize = 2 * W;
/// The image rows around the one in work, with a border. Row y lies in place y modulo their number.
struct Around<'a> {
    image: &'a [f32],
    classes: Option<&'a [u8]>,
    columns: usize,
    radius: usize,
    wide: usize,
    ring: Vec<i32>,
    kinds: Vec<u8>,
    /// The class of every row and group of pixels whose surroundings have no other one, else `MIXED`.
    plain: Vec<u16>,
}
const MIXED: u16 = 256;
impl Around<'_> {
    fn place(&self, y: isize) -> usize { y.rem_euclid(2 * self.radius as isize + 1) as usize }
    fn groups(&self) -> usize { self.columns.div_ceil(G) }
    fn bring(&mut self, y: isize) {
        let from = y.clamp(0, (self.image.len() / self.columns) as isize - 1) as usize * self.columns;
        let (to, groups) = (self.place(y), self.groups());
        border(&self.image[from..][..self.columns], &mut self.ring[to * self.wide..][..self.wide], |v| key(v.to_bits() as i32));
        let Some(classes) = self.classes else { return };
        let kinds = &mut self.kinds[to * self.wide..][..self.wide];
        border(&classes[from..][..self.columns], kinds, |c| c);
        for (g, plain) in self.plain[to * groups..][..groups].iter_mut().enumerate() {
            let part = &kinds[SIDE + g * G - self.radius..][..G + 2 * self.radius];
            *plain = if part.iter().fold(true, |same, &c| same & (c == part[0])) { part[0].into() } else { MIXED };
        }
    }
    fn lines<'a, T>(&self, y: isize, ring: &'a [T]) -> Vec<&'a [T]> {
        let r = self.radius as isize;
        if ring.is_empty() { Vec::new() } else { (y - r..=y + r).map(|y| &ring[self.place(y) * self.wide..][..self.wide]).collect() }
    }
    /// Marks the groups of row `y` whose windows hold several classes.
    fn mixed(&self, y: isize, out: &mut [bool]) {
        if self.classes.is_none() { return }
        let (groups, r) = (self.groups(), self.radius as isize);
        let own = &self.plain[self.place(y) * groups..][..groups];
        for (out, &own) in out.iter_mut().zip(own) { *out = own == MIXED }
        for line in y - r..=y + r {
            for ((out, &own), &near) in out.iter_mut().zip(own).zip(&self.plain[self.place(line) * groups..]) { *out |= near != own }
        }
    }
}
/// Copies a row and repeats its ends.
fn border<S: Copy, T: Copy>(from: &[S], to: &mut [T], turn: impl Fn(S) -> T) {
    to[..SIDE].fill(turn(from[0]));
    to[SIDE + from.len()..].fill(turn(from[from.len() - 1]));
    for (to, &from) in to[SIDE..].iter_mut().zip(from) { *to = turn(from) }
}

/// Median of every pixel's window. Pixels beyond the border are those at the border.
/// With `classes`, only pixels of the same class as the one in the middle count.
pub fn median(image: &[f32], classes: Option<&[u8]>, columns: usize, radius: usize, out: &mut [f32]) { run(image, classes, columns, radius, false, out) }
/// Turns the median without classes in `out` into the one with classes. Only windows with several classes change.
pub(super) fn refine(image: &[f32], classes: &[u8], columns: usize, radius: usize, out: &mut [f32]) { run(image, Some(classes), columns, radius, true, out) }
fn run(image: &[f32], classes: Option<&[u8]>, columns: usize, radius: usize, known: bool, out: &mut [f32]) {
    let window = &Window::new(radius);
    if image.is_empty() { return }
    assert!(columns > 0 && image.len() % columns == 0 && out.len() == image.len() && classes.is_none_or(|c| c.len() == image.len()), "bismuth::pli: images of equal size with full rows needed");
    let (wide, rank) = (columns.next_multiple_of(W) + 2 * SIDE, window.cells.len() / 2);
    let task = (1usize << 14).div_ceil(columns).max(4);
    each(out.chunks_mut(task * columns).enumerate(), |(t, out)| {
        let deep = 2 * radius + 1;
        let kept = if classes.is_some() { deep } else { 0 };
        let mut around = Around { image, classes, columns, radius, wide, ring: vec![0; deep * wide], kinds: vec![0; kept * wide], plain: vec![0; kept * columns.div_ceil(G)] };
        let mut values = vec![Block([0; W]); window.cells.len()];
        let mut strips: Vec<_> = window.strips.iter().map(|s| vec![Block([0; W]); s.values.len() * reached(radius)]).collect();
        let (mut mixed, mut near) = (vec![false; columns.div_ceil(G)], vec![[0; W]; window.cells.len()]);
        let (first, reach) = ((t * task) as isize, radius as isize);
        for y in first - reach..first + reach { around.bring(y) }
        for (y, out) in (first..).zip(out.chunks_mut(columns)) {
            around.bring(y + reach);
            let (rows, kinds) = (around.lines(y, &around.ring), around.lines(y, &around.kinds));
            around.mixed(y, &mut mixed);
            let mut next = usize::MAX;
            for (b, (out, mixed)) in out.chunks_mut(W).zip(mixed.chunks(W / G)).enumerate() {
                if known || mixed.iter().all(|&m| m) { continue }
                gather(window, &rows, SIDE + b * W, next == b, &mut strips, &mut values);
                next = b + 1;
                compare(&window.sorted.0, &mut values, 1, 0);
                for (out, &v) in out.iter_mut().zip(&select(&window.sorted.1, rank, &values).0) { *out = f32::from_bits(key(v) as u32) }
            }
            let mut groups = (0..mixed.len()).filter(|&g| mixed[g]).peekable();
            while groups.peek().is_some() {
                let some: [Option<usize>; W / G] = core::array::from_fn(|_| groups.next());
                separate(window, &rows, &kinds, &some.map(|g| SIDE + g.unwrap_or(0) * G), &mut near, &mut values);
                compare(&window.any.0, &mut values, 1, 0);
                let found = select(&window.any.1, rank, &values);
                for (g, found) in some.iter().zip(found.0.chunks(G)) { if let Some(g) = g {
                    for (out, &v) in out[g * G..].iter_mut().zip(found) { *out = f32::from_bits(key(v) as u32) }
                } }
            }
        }
    });
}
