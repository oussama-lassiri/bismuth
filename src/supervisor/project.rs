//! Coarse work order for one project. Different projects can submit concurrently.
use super::{Answer, Instant, MesonTable, Supervisor};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

pub struct Stage<'a> {
    /// Indices of earlier stages, in the order required by this consumer.
    pub needs: &'a [usize],
    /// Soft target. A shared prerequisite inherits its earliest dependent deadline.
    pub deadline: Option<Instant>,
}

impl Supervisor {
    /// Run one stage at a time on the caller's thread (e.g. the CUDA context owner).
    /// Call submit inside run to use this supervisor's routing and verification.
    /// Returns terminal reports in input order. Intermediate reports are released
    /// after their last consumer, subject to the separate retention budget.
    pub fn project(
        &self,
        stages: &[Stage<'_>],
        mut run: impl FnMut(usize, &[Arc<MesonTable>]) -> Answer,
    ) -> Result<Vec<Arc<MesonTable>>, &'static str> {
        let n = stages.len();
        let mut children = vec![Vec::new(); n];
        let mut deadlines: Vec<_> = stages.iter().map(|s| s.deadline).collect();
        let mut missing: Vec<_> = stages.iter().map(|s| s.needs.len()).collect();
        for (i, s) in stages.iter().enumerate().rev() {
            for &p in s.needs {
                if p >= i {
                    return Err("prerequisites must precede their consumers");
                }
                children[p].push(i);
                if let Some(limit) = deadlines[i] {
                    deadlines[p] = Some(deadlines[p].unwrap_or(limit).min(limit));
                }
            }
        }
        // Earliest deadline, then greatest number of direct consumers, then input order.
        let priority = |i: usize| (deadlines[i].map(Reverse), children[i].len(), Reverse(i));
        let mut ready: BinaryHeap<_> = (0..n).filter(|&i| missing[i] == 0).map(priority).collect();
        let mut remaining: Vec<_> = children.iter().map(Vec::len).collect();
        let mut reports: Vec<Option<Arc<MesonTable>>> = vec![None; n];
        while let Some((_, _, Reverse(i))) = ready.pop() {
            let inputs: Vec<_> = stages[i]
                .needs
                .iter()
                .map(|&p| {
                    remaining[p] -= 1;
                    if remaining[p] == 0 {
                        reports[p].take().unwrap()
                    } else {
                        reports[p].as_ref().unwrap().clone()
                    }
                })
                .collect();
            reports[i] = Some(run(i, &inputs)?);
            for &child in &children[i] {
                missing[child] -= 1;
                if missing[child] == 0 {
                    ready.push(priority(child));
                }
            }
        }
        Ok(reports.into_iter().flatten().collect())
    }
}
