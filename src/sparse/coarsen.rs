//! Smoothed aggregation: groups strongly coupled unknowns and builds the smaller system for them.
use super::Csr;
use crate::iterative::{each, CHUNK};
use std::sync::{atomic::{AtomicUsize, Ordering::Relaxed}, Mutex};

/// Sums up one sparse row at a time. A mark counts only if it points into the current row, so marks are never cleared.
pub(super) struct Row { mark: Vec<u32>, entries: Vec<(u32, f64)>, added: usize }
impl Row {
    #[inline(always)]
    pub fn add(&mut self, column: u32, value: f64) {
        let at = self.mark[column as usize] as usize;
        if self.entries.get(at).is_some_and(|e| e.0 == column) { self.entries[at].1 += value; return }
        self.mark[column as usize] = self.entries.len() as u32;
        self.entries.push((column, value));
    }
}

/// Builds a matrix on all threads: `fill(i, row)` adds up the entries of row `i`. Gives up when that takes more than
/// `most` operations, before the result has filled in and used up the memory.
fn build(rows: usize, cols: usize, most: usize, fill: impl Fn(usize, &mut Row) + Sync) -> Option<Csr<f64>> {
    let work = AtomicUsize::new(0);
    let mut parts = vec![(Vec::new(), Vec::new(), Vec::new()); rows.div_ceil(CHUNK / 4)];
    let spare = Mutex::new(Vec::new());
    each(parts.iter_mut().enumerate(), |(t, (len, col, val))| {
        let mut row = spare.lock().unwrap().pop().unwrap_or_else(|| Row { mark: vec![0; cols], entries: Vec::new(), added: 0 });
        for i in t * (CHUNK / 4)..((t + 1) * (CHUNK / 4)).min(rows) {
            if work.load(Relaxed) > most { break }
            row.entries.clear();
            fill(i, &mut row);
            row.entries.sort_unstable_by_key(|e| e.0);
            len.push(row.entries.len());
            for &(c, v) in &row.entries { col.push(c); val.push(v) }
            row.added += 16 * row.entries.len(); // a stored entry costs more than an addition, above all memory
            if row.added > 1 << 16 { work.fetch_add(core::mem::take(&mut row.added), Relaxed); }
        }
        work.fetch_add(core::mem::take(&mut row.added), Relaxed);
        spare.lock().unwrap().push(row);
    });
    if work.into_inner() > most { return None }
    let mut start = vec![0; 1];
    for n in parts.iter().flat_map(|p| &p.0) { start.push(start.last().unwrap() + n) }
    let (mut col, mut val) = (vec![0; start[rows]], vec![0.0; start[rows]]);
    let (mut c, mut v, mut targets) = (&mut col[..], &mut val[..], Vec::new());
    for part in &parts {
        let (c0, v0);
        (c0, c) = c.split_at_mut(part.1.len());
        (v0, v) = v.split_at_mut(part.1.len());
        targets.push((c0, v0, part));
    }
    each(targets.into_iter(), |(c, v, part)| { c.copy_from_slice(&part.1); v.copy_from_slice(&part.2) });
    Some(Csr { rows, cols, start: start.into(), col: col.into(), val })
}

pub(super) fn multiply(a: &Csr<f64>, b: &Csr<f64>, most: usize) -> Option<Csr<f64>> {
    build(a.rows, b.cols, most, |i, row| for e in a.start[i]..a.start[i + 1] {
        let (j, v) = (a.col[e] as usize, a.val[e]);
        row.added += b.start[j + 1] - b.start[j];
        for e in b.start[j]..b.start[j + 1] { row.add(b.col[e], v * b.val[e]) }
    })
}

pub(super) fn transpose(a: &Csr<f64>) -> Csr<f64> {
    let mut start = vec![0; a.cols + 2];
    for &c in a.col.iter() { start[c as usize + 2] += 1 }
    for i in 2..start.len() { start[i] += start[i - 1] }
    let (mut col, mut val) = (vec![0; a.col.len()], vec![0.0; a.col.len()]);
    for i in 0..a.rows { for e in a.start[i]..a.start[i + 1] {
        let at = &mut start[a.col[e] as usize + 1];
        (col[*at], val[*at]) = (i as u32, a.val[e]);
        *at += 1;
    } }
    start.pop();
    Csr { rows: a.cols, cols: a.rows, start: start.into(), col: col.into(), val }
}

const NONE: u32 = u32::MAX;
/// Interpolation from groups of unknowns that depend strongly on each other, smoothed by one Jacobi step.
/// A coupling is strong if, in either direction, it exceeds `weak` times the geometric mean of the largest ones of both
/// rows. All others are added to the diagonal. Rows that are coupled mostly in one direction, as by a strong flow, are not
/// smoothed: that would make the smaller systems unstable. An unknown that is coupled to very many others, such as the
/// surroundings of a body, stays an unknown of its own in every smaller system. In a group with the others it would couple all
/// groups to each other, and the smaller systems would fill in.
pub(super) fn interpolation(a: &Csr<f64>, symmetric: bool, weak: f64) -> Option<Csr<f64>> {
    let range = |i: usize| a.start[i]..a.start[i + 1];
    let hub = |i: usize| range(i).len() > 500 && range(i).len() > 10 * (a.val.len() / a.rows);
    let mut most = vec![0.0; a.rows];
    each(most.chunks_mut(CHUNK).enumerate(), |(c, most)| for (i, most) in most.iter_mut().enumerate() {
        *most = a.row(c * CHUNK + i).filter(|e| e.0 != c * CHUNK + i).fold(0.0, |m: f64, e| m.max(e.1.abs()));
    });
    // Products of two entries can leave the range where the entries do not.
    let root: Vec<f64> = most.iter().map(|v| v.sqrt()).collect();
    let (mut strong, mut one_way) = (vec![false; a.val.len()], vec![false; a.rows]);
    let mut rest = &mut strong[..];
    let mut parts = Vec::new();
    for (c, one_way) in one_way.chunks_mut(CHUNK).enumerate() {
        let (lo, part);
        lo = c * CHUNK;
        (part, rest) = rest.split_at_mut(a.start[lo + one_way.len()] - a.start[lo]);
        parts.push((lo, part, one_way));
    }
    let reverse = |i: usize, j: usize| a.col[range(j)].binary_search(&(i as u32)).map_or(0.0, |at| a.val[a.start[j] + at]);
    each(parts.into_iter(), |(lo, part, one_way)| for (i, one_way) in (lo..).zip(one_way) {
        let part = &mut part[a.start[i] - a.start[lo]..a.start[i + 1] - a.start[lo]];
        let (mut any, mut diagonal, mut others, mut gap, mut both) = (false, 0.0, 0.0, 0.0, 0.0);
        for ((j, v), strong) in a.row(i).zip(part.iter_mut()) {
            if j == i { diagonal = v.abs(); continue }
            let back = if symmetric { v } else { reverse(i, j) };
            others += v.abs();
            *strong = f64::max(v.abs(), back.abs()) > weak * root[i] * root[j] && !hub(i) && !hub(j);
            any |= *strong;
            if *strong { gap += f64::abs(v - back); both += v.abs() + back.abs() }
        }
        *one_way = gap > 0.5 * both;
        // Next to much larger couplings, a row may have only weak ones. It follows the largest of them, unless the diagonal
        // outweighs them all: then it stays out, because smoothing alone solves it.
        if !any && others > 0.2 * diagonal && !hub(i) { for ((j, v), strong) in a.row(i).zip(part) { *strong = j != i && v.abs() == most[i] } }
    });
    let mut group = vec![NONE; a.rows];
    let mut groups = 0;
    for i in (0..a.rows).filter(|&i| hub(i)) { group[i] = groups; groups += 1 }
    for i in 0..a.rows {
        if group[i] != NONE || !strong[range(i)].contains(&true) { continue }
        if let Some(e) = range(i).find(|&e| strong[e] && hub(a.col[e] as usize)) { group[i] = group[a.col[e] as usize]; continue }
        group[i] = groups;
        for e in range(i).filter(|&e| strong[e]) { group[a.col[e] as usize] = groups }
        for e in range(i).filter(|&e| strong[e]) {
            let near = a.col[e] as usize;
            for e in range(near).take(1000) { // a dense row must not be read once for every other row
                let far = a.col[e] as usize; // joins unless it gets a centre next to it later
                if group[far] == NONE && strong[e] { group[far] = groups }
            }
        }
        groups += 1;
    }
    // Later centres may have taken over every member of an earlier group.
    let mut name = vec![NONE; groups as usize];
    let mut count = 0;
    for g in group.iter_mut().filter(|g| **g != NONE) {
        let n = &mut name[*g as usize];
        if *n == NONE { *n = count; count += 1 }
        *g = *n;
    }
    build(a.rows, count as usize, usize::MAX, |i, row| {
        let (mut diagonal, mut others) = (0.0, 0.0);
        for e in range(i) { if strong[e] { others += a.val[e].abs() } else { diagonal += a.val[e] } }
        // Large positive couplings may leave a small or negative diagonal. It is kept, or constants would no longer be
        // interpolated exactly, but its absolute value bounds the step.
        let omega = if one_way[i] || hub(i) { 0.0 } else { 4.0 / 3.0 / (f64::abs(diagonal) + others) };
        if group[i] != NONE { row.add(group[i], 1.0 - omega * diagonal) }
        for e in range(i).filter(|&e| strong[e]) {
            let g = group[a.col[e] as usize];
            if g != NONE { row.add(g, -omega * a.val[e]) }
        }
    })
}
