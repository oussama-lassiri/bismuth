//! Group requesters by exact work sets, not by their names or similar timings.
use super::{Plan, Stats, Task};
use std::collections::{BTreeMap, HashMap};

pub(super) struct Roster {
    primary: Vec<usize>,
    pub base: usize,
    pub active: usize,
    pressure: usize,
    quiet: usize,
}

impl Roster {
    pub fn new(plan: &Plan, tasks: &[Task], capacity: usize, stats: &mut Stats) -> Self {
        let mut demand = BTreeMap::<u64, Vec<usize>>::new();
        for (i, n) in plan.nodes.iter().enumerate() {
            for &request in &n.consumers {
                let ids = demand.entry(tasks[request].team).or_default();
                if ids.last() != Some(&i) {
                    ids.push(i);
                }
            }
        }
        let mut groups = HashMap::new();
        let mut owners = HashMap::new();
        for (team, work) in demand {
            let next = groups.len();
            let lead = *groups.entry(work).or_insert(next);
            owners.insert(team, lead % capacity);
        }
        let primary = plan
            .nodes
            .iter()
            .map(|n| owners[&tasks[n.original].team])
            .collect();
        stats.teams = owners.len();
        stats.merged_teams = owners.len() - groups.len();
        let base = groups.len().min(capacity);
        stats.peak_supervisors = base;
        Self {
            primary,
            base,
            active: base,
            pressure: 0,
            quiet: 0,
        }
    }

    pub fn owns(&self, slot: usize, id: usize) -> bool {
        self.primary[id] == slot
    }

    // Two consecutive backlog observations to scale up; three quiet
    // observations to park a helper. Never revoke an in-flight inspection.
    pub fn adjust(&mut self, backlog: usize, busy: &[bool], stats: &mut Stats) {
        if backlog > self.active {
            self.pressure += 1;
            self.quiet = 0;
        } else {
            self.pressure = 0;
            self.quiet = if backlog == 0 { self.quiet + 1 } else { 0 };
        }
        if self.pressure >= 2 && self.active < busy.len() {
            self.active += 1;
            self.pressure = 0;
            stats.helpers_added += 1;
            stats.peak_supervisors = stats.peak_supervisors.max(self.active);
        }
        if self.quiet >= 3 && self.active > self.base && !busy[self.active - 1] {
            self.active -= 1;
            self.quiet = 0;
            stats.helpers_released += 1;
        }
    }
}
