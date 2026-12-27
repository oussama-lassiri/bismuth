use super::{unsigned_zero, Job, Manifest, Mode, Report, Route, Task};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

pub(super) type Ready = BinaryHeap<(Option<Reverse<Instant>>, bool, bool, usize, Reverse<usize>)>;

pub(super) struct Node {
    pub job: Job,
    pub original: usize,
    pub consumers: Vec<usize>,
    pub parents: Vec<usize>,
    pub children: Vec<usize>,
    pub missing: usize,
    pub readers: usize,
    pub deadline: Option<Instant>,
    pub answer: Option<Report>,
    pub attempts: Vec<usize>,
}

pub(super) struct Plan {
    pub partition: Option<(usize, usize)>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<usize>,
    pub repeats: usize,
}

impl Plan {
    pub fn new(tasks: &[Task], mode: Mode) -> Result<Self, &'static str> {
        let mut by_id = HashMap::new();
        let mut nodes: Vec<Node> = Vec::new();
        let mut aliases: Vec<usize> = Vec::new();
        let mut consumed = vec![false; tasks.len()];
        let mut repeats = 0;
        for (i, t) in tasks.iter().enumerate() {
            let mut j = t.job;
            if !matches!(j.preferred, Route::Gpu | Route::Cpu)
                || !j.tolerance.is_finite()
                || j.tolerance < 0.
                || j.bytes()
                    .is_none_or(|n| n == 0 || n > isize::MAX as usize - super::storage::OVERHEAD)
            {
                return Err("invalid task");
            }
            // Only ordered, exact common operations are shared. No reassociation
            // of floating point expressions or substitution of a looser answer.
            let mut m = Manifest::default();
            m.update(b"bismuth/task/v2");
            m.update(&j.id);
            let tolerance = unsigned_zero(j.tolerance).to_bits();
            for x in [j.rows as u64, j.cols as u64, tolerance] {
                m.update(&x.to_le_bytes());
            }
            m.update(&[if j.flexible {
                0
            } else if j.preferred == Route::Cpu {
                1
            } else {
                2
            }]);
            let mut parents = Vec::new();
            for &p in &t.needs {
                if p >= i {
                    return Err("tasks must follow their inputs");
                }
                consumed[p] = true;
                let id = aliases[p];
                m.update(&nodes[id].job.id);
                parents.push(id);
            }
            j.id = m.finish();
            let id = nodes.len();
            if let Some(&first) = by_id.get(&j.id) {
                repeats += 1;
                if matches!(mode, Mode::Active | Mode::Auto) {
                    let node: &mut Node = &mut nodes[first];
                    node.consumers.push(i);
                    node.deadline = earliest(node.deadline, t.deadline);
                    aliases.push(first);
                    continue;
                }
            }
            by_id.insert(j.id, id);
            aliases.push(id);
            for &p in &parents {
                nodes[p].children.push(id);
            }
            nodes.push(Node {
                job: j,
                original: i,
                consumers: vec![i],
                missing: parents.len(),
                parents,
                children: Vec::new(),
                readers: 0,
                deadline: t.deadline,
                answer: None,
                attempts: Vec::new(),
            });
        }
        for i in (0..nodes.len()).rev() {
            nodes[i].readers = nodes[i].children.len();
            let (before, tail) = nodes.split_at_mut(i);
            for &p in &tail[0].parents {
                before[p].deadline = earliest(before[p].deadline, tail[0].deadline);
            }
        }
        let mut outputs = Vec::new();
        for (i, &id) in aliases.iter().enumerate() {
            if tasks[i].deliver || !consumed[i] {
                outputs.push(id);
                nodes[id].readers += 1;
            }
        }
        Ok(Self {
            partition: None,
            nodes,
            outputs,
            repeats,
        })
    }

    pub fn queue(&self, id: usize, ready: &mut Ready) {
        let n = &self.nodes[id];
        // Drain ready consumers to release parent payloads. Prefer our stripe
        // of a common plan, then take unclaimed work from other peers.
        let local = self.partition.is_none_or(|(rank, size)| id % size == rank);
        ready.push((
            n.deadline.map(Reverse),
            !n.parents.is_empty(),
            local,
            n.children.len(),
            Reverse(id),
        ));
    }

    pub fn publish(&mut self, id: usize, answer: Report, ready: &mut Ready) {
        let (before, tail) = self.nodes.split_at_mut(id);
        let (current, after) = tail.split_first_mut().unwrap();
        current.answer = (current.readers != 0).then_some(answer);
        for &p in &current.parents {
            before[p].readers -= 1;
            if before[p].readers == 0 {
                before[p].answer = None;
            }
        }
        let mut unlocked = Vec::new();
        for &child in &current.children {
            let dep = &mut after[child - id - 1];
            dep.missing -= 1;
            if dep.missing == 0 {
                unlocked.push(child);
            }
        }
        for child in unlocked {
            self.queue(child, ready);
        }
    }
}

fn earliest(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    a.into_iter().chain(b).min()
}
