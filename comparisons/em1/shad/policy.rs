//! Benchmark-only. The sole admitted input class is the tested Light mass.
#![cfg_attr(not(test), no_std)]
pub struct ShadConfig {
    pub enabled: bool,
    pub n_def: usize,
    pub max_cond_e: f64,
    pub fallback_mv_cap: usize,
}

impl ShadConfig {
    pub fn for_mass(m0: f64) -> Self {
        let enabled = m0 == -0.33;
        Self {
            enabled,
            n_def: if enabled { 64 } else { 0 },
            max_cond_e: 1e5,
            fallback_mv_cap: 28,
        }
    }
}

#[repr(C)]
pub struct ShadTelemetry {
    pub setup_ms: f64,
    pub projection_ms: f64, // per input
    pub cond_number_e: f64,
    pub truncated_modes: usize,
    pub fallback_triggered: bool,
}

impl ShadTelemetry {
    fn assess(&mut self, cfg: &ShadConfig, mv: usize, verified: bool) {
        self.fallback_triggered = !(cfg.enabled
            && verified
            && (1..cfg.fallback_mv_cap).contains(&mv)
            && self.truncated_modes < cfg.n_def
            && self.setup_ms.is_finite()
            && self.setup_ms > 0.
            && self.projection_ms > 0.
            && self.projection_ms <= 12.
            && (1.0..=cfg.max_cond_e).contains(&self.cond_number_e));
    }
}

// C++ verifies every lane against the full CPU operator before setting verified.
#[no_mangle]
pub extern "C" fn shad_accept(
    mass: f64,
    rank: usize,
    mv: usize,
    verified: bool,
    mut t: ShadTelemetry,
) -> bool {
    let mut cfg = ShadConfig::for_mass(mass);
    if !matches!(rank, 32 | 64) || rank > cfg.n_def {
        return false;
    }
    cfg.n_def = rank;
    t.assess(&cfg, mv, verified);
    !t.fallback_triggered
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record() -> ShadTelemetry {
        ShadTelemetry {
            setup_ms: 2.,
            projection_ms: 12.,
            cond_number_e: 1e5,
            truncated_modes: 1,
            fallback_triggered: false,
        }
    }
    #[test]
    fn fail_closed() {
        let ok = |r| shad_accept(-0.33, 64, 26, true, r);
        assert!(ok(record()));
        assert!(!ok(ShadTelemetry {
            projection_ms: 12.00001,
            ..record()
        }));
        assert!(!ok(ShadTelemetry {
            setup_ms: f64::NAN,
            ..record()
        }));
        assert!(!ok(ShadTelemetry {
            cond_number_e: f64::INFINITY,
            ..record()
        }));
        assert!(!ok(ShadTelemetry {
            truncated_modes: 64,
            ..record()
        }));
        assert!(!shad_accept(-0.33, 64, 28, true, record()));
        assert!(!shad_accept(-0.33, 32, 14, false, record()));
        for mass in [0.15, 0., f64::NAN] {
            assert_eq!(ShadConfig::for_mass(mass).n_def, 0);
            assert!(!shad_accept(mass, 32, 4, true, record()));
        }
    }
}
