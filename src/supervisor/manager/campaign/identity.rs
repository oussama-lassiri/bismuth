use super::{Manifest, MesonOp, Series};

/// Bind the campaign to the actual data, not to an application-provided
/// file name or allocation address. Do this once while taking the borrow.
pub(super) fn fingerprint(s: &Series) -> Result<[u8; 32], &'static str> {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    };
    // Logical stripes do not depend on host core count or completion order.
    let lanes = if s.op.lat.vol < 1024 { 1 } else { 64 };
    let parts: Vec<_> = (0..lanes).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    crate::parallel_team(lanes, &|| loop {
        let lane = next.fetch_add(1, Ordering::Relaxed);
        if lane >= lanes {
            break;
        }
        parts[lane].set(part(s, lane, lanes)).unwrap();
    });
    let mut m = Manifest::default();
    m.update(b"bismuth/physics/tree/v1");
    for p in parts {
        m.update(&p.into_inner().unwrap()?);
    }
    Ok(m.finish())
}

fn stripe<T>(x: &[T], lane: usize, lanes: usize) -> &[T] {
    let step = x.len().div_ceil(lanes);
    &x[(lane * step).min(x.len())..((lane + 1) * step).min(x.len())]
}

fn part(s: &Series, lane: usize, lanes: usize) -> Result<[u8; 32], &'static str> {
    let op = s.op;
    let lat = &op.lat;
    let mut m = Manifest::default();
    m.update(b"bismuth/physics/v1");
    for n in
        lat.dims
            .into_iter()
            .chain([lat.vol, lat.half, s.vectors, s.batch, s.iterations as usize])
    {
        m.update(&(n as u64).to_le_bytes());
    }
    for indices in [
        lat.fwd.as_flattened(),
        lat.bwd.as_flattened(),
        &lat.lex_of_eo,
        &lat.eo_of_lex,
    ] {
        m.update(&(indices.len() as u64).to_le_bytes());
        for &i in stripe(indices, lane, lanes) {
            m.update(&(i as u64).to_le_bytes());
        }
    }
    m.update(&(op.t_wrap.len() as u64).to_le_bytes());
    m.update(stripe(&op.t_wrap, lane, lanes));
    macro_rules! field {
        ($values:expr) => {{
            let values = $values;
            m.update(&(values.len() as u64).to_le_bytes());
            for v in values {
                if !v.is_finite() {
                    return Err("nonfinite campaign input");
                }
                m.update(&v.to_le_bytes());
            }
        }};
    }
    field!(&[op.m0, op.c_sw]);
    field!(stripe(op.links12_f32.as_flattened(), lane, lanes));
    field!(stripe(op.links12_f64.as_flattened(), lane, lanes));
    macro_rules! clovers {
        ($bank:expr) => {{
            m.update(&($bank.len() as u64).to_le_bytes());
            for c in stripe(&$bank, lane, lanes) {
                field!(c.d.as_flattened());
                field!(c.u.as_flattened().as_flattened());
            }
        }};
    }
    clovers!(op.clover_f32);
    clovers!(op.clover_inv_f32);
    clovers!(op.clover_f64);
    clovers!(op.clover_inv_f64);
    field!(stripe(s.basis.as_flattened(), lane, lanes));
    Ok(m.finish())
}

pub(super) fn operators(n: usize, banks: [&[MesonOp]; 2]) -> Result<[u8; 32], &'static str> {
    let mut m = Manifest::default();
    m.update(b"bismuth/connected/v1");
    for bank in banks {
        if bank.is_empty() {
            return Err("empty operator bank");
        }
        m.update(&(bank.len() as u64).to_le_bytes());
        for op in bank {
            let (tag, values, expected) = match op {
                MesonOp::Diagonal(d) => (0, *d, n),
                MesonOp::Paired(h) => (1, h.as_flattened(), n * n / 2),
                MesonOp::Cross(h) => (2, h.as_flattened(), n * n / 2),
            };
            if values.len() != expected || !values.iter().all(|v| v.is_finite()) {
                return Err("invalid meson operator");
            }
            m.update(&[tag]);
            for x in values {
                m.update(&x.to_le_bytes());
            }
        }
    }
    Ok(m.finish())
}
