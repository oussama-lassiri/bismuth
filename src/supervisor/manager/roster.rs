//! Group requesters by exact work sets, not by their names or similar timings.
use super::{Plan, Stats, Task};
use std::collections::{BTreeMap, HashMap};

pub(super) struct Roster {
    primary: Vec<usize>,
    pending: Vec<bool>,
    remaining: usize,
    review_at: usize,
    leads: HashMap<u64, usize>,
    pub base: usize,
    pub active: usize,
    pressure: usize,
    quiet: usize,
}

impl Roster {
    pub fn new(plan: &Plan, tasks: &[Task], capacity: usize, stats: &mut Stats) -> Self {
        let count = plan.nodes.len();
        let mut roster = Self {
            primary: vec![0; count],
            pending: vec![true; count],
            remaining: count,
            review_at: count / 2,
            leads: HashMap::new(),
            base: 0,
            active: 0,
            pressure: 0,
            quiet: 0,
        };
        roster.group(plan, tasks, capacity, stats);
        stats.teams = roster.leads.len();
        stats.peak_supervisors = roster.base;
        roster
    }

    // Revisit at successive halvings, not on every kernel or queue event.
    // Once two remaining sets agree, removing a finished task cannot split them.
    pub fn completed(
        &mut self,
        id: usize,
        plan: &Plan,
        tasks: &[Task],
        capacity: usize,
        stats: &mut Stats,
    ) {
        self.pending[id] = false;
        self.remaining -= 1;
        if self.remaining > 0 && self.remaining == self.review_at && self.leads.len() > 1 {
            self.review_at = self.remaining / 2;
            self.group(plan, tasks, capacity, stats);
        }
    }

    fn group(&mut self, plan: &Plan, tasks: &[Task], capacity: usize, stats: &mut Stats) {
        let mut demand = BTreeMap::<u64, Vec<usize>>::new();
        for (i, n) in plan.nodes.iter().enumerate() {
            if self.pending[i] {
                for &request in &n.consumers {
                    let ids = demand.entry(tasks[request].team).or_default();
                    if ids.last() != Some(&i) {
                        ids.push(i);
                    }
                }
            }
        }
        let mut groups = HashMap::new();
        let mut owners = HashMap::new();
        for (team, work) in demand {
            let next = groups.len();
            owners.insert(team, *groups.entry(work).or_insert(next));
        }
        if self.leads.is_empty() {
            stats.merged_teams = owners.len() - groups.len();
        } else {
            let old = owners
                .keys()
                .map(|t| self.leads[t])
                .collect::<std::collections::HashSet<_>>();
            stats.regrouped_teams += old.len() - groups.len();
        }
        for (i, n) in plan.nodes.iter().enumerate() {
            if self.pending[i] {
                self.primary[i] = owners[&tasks[n.original].team] % capacity;
            }
        }
        self.leads = owners;
        let base = groups.len().min(capacity);
        stats.leads_released += self.base.saturating_sub(base);
        // Park excess slots after they return; busy inspections are never revoked.
        self.active = base + (self.active - self.base);
        self.base = base;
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
