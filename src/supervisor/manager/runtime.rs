use super::super::{
    monitor::{watch, Trace},
    storage,
};
use super::lease;
use super::model::Model;
use super::roster::Roster;
use super::service::{Duty, Outcome, Packet};
use super::{Batch, Device, Duration, Instant, Job, Manager, Mode, Plan, Route, Stats, Task, Work};
use std::cell::OnceCell;
use std::collections::{HashSet, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::thread;

type Assignment = (Vec<Packet>, Vec<Work>);
enum Event {
    Finished(usize, Duration, Vec<Packet>, Batch, Trace),
    Processed(usize, Packet, Result<Outcome, &'static str>),
    Failed(&'static str),
}

// A worker exit must not strand the other workers waiting for new assignments.
fn guarded(events: Sender<Event>, run: impl FnOnce(&Sender<Event>) -> Result<(), &'static str>) {
    let result =
        catch_unwind(AssertUnwindSafe(|| run(&events))).unwrap_or(Err("manager worker panicked"));
    if let Err(message) = result {
        let _ = events.send(Event::Failed(message));
    }
}

struct Pool {
    compute: Vec<Sender<Assignment>>,
    supervise: Vec<Sender<(Packet, Duty)>>,
    events: Receiver<Event>,
}

impl Manager {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute<F>(
        &mut self,
        started: Instant,
        mode: Mode,
        tasks: &[Task],
        devices: &[Device],
        initialize: &(impl Fn(Device) -> Result<F, &'static str> + Sync),
        inspect: &(impl Fn(usize, &super::MesonTable) -> bool + Sync),
        plan: &mut Plan,
        stats: &mut Stats,
        sink: Option<&mut super::Sink<'_>>,
    ) -> Result<(), &'static str>
    where
        F: FnMut(&[Work]) -> Batch,
    {
        let active = matches!(mode, Mode::Active | Mode::Auto);
        let directory = if active { self.directory.clone() } else { None };
        thread::scope(|scope| {
            let (events, rx) = channel();
            let mut pool = Pool {
                compute: vec![],
                supervise: vec![],
                events: rx,
            };
            for (slot, &device) in devices.iter().enumerate() {
                let (tx, rx) = channel::<Assignment>();
                pool.compute.push(tx);
                let events = events.clone();
                scope.spawn(move || {
                    guarded(events, |events| {
                        let mut worker = None;
                        for (packets, inputs) in rx {
                            if worker.is_none() {
                                match initialize(device) {
                                    Ok(w) => worker = Some(w),
                                    Err(error) => {
                                        if events
                                            .send(Event::Finished(
                                                slot,
                                                Duration::ZERO,
                                                packets,
                                                Err(error),
                                                Trace::default(),
                                            ))
                                            .is_err()
                                        {
                                            break;
                                        }
                                        continue;
                                    }
                                }
                            }
                            let start = Instant::now();
                            let (result, trace) = watch(|| worker.as_mut().unwrap()(&inputs));
                            if events
                                .send(Event::Finished(
                                    slot,
                                    start.elapsed(),
                                    packets,
                                    result,
                                    trace,
                                ))
                                .is_err()
                            {
                                break;
                            }
                        }
                        Ok(())
                    })
                });
            }
            // Park unused supervisors. A promotion changes how many receive work,
            // not how many times the OS must start a thread.
            let count = self.max_supervisors.min(plan.nodes.len());
            for slot in 0..count {
                let (tx, rx) = channel::<(Packet, Duty)>();
                pool.supervise.push(tx);
                let events = events.clone();
                let dir = directory.as_deref();
                scope.spawn(move || {
                    guarded(events, |events| {
                        for (mut packet, duty) in rx {
                            let outcome = packet.process(duty, dir, inspect);
                            if events
                                .send(Event::Processed(slot, packet, outcome))
                                .is_err()
                            {
                                break;
                            }
                        }
                        Ok(())
                    })
                });
            }
            drop(events);
            let roster = Roster::new(plan, tasks, count, stats);
            let mut dispatch = Dispatch {
                started,
                manager: self,
                plan,
                tasks,
                devices,
                active,
                auto: mode == Mode::Auto,
                stats,
                sink,
                pool,
                running: vec![None; devices.len()],
                supervising: vec![false; count],
                roster,
                waiting: Default::default(),
                checking: VecDeque::new(),
                prepared: vec![],
                delayed: vec![],
                blocked_since: Default::default(),
                outstanding: 0,
                reserved: 0,
                done: 0,
            };
            dispatch.drive()
        })
    }
}

/// What the choice of a device reads, apart from the task itself.
pub(super) struct State<'a> {
    pub model: &'a Model,
    pub devices: &'a [Device],
    pub running: &'a [Option<(Job, usize, Instant)>],
    pub active: bool,
    pub auto: bool,
    /// Tasks still to be assigned.
    pub ahead: usize,
}

impl State<'_> {
    /// The first of these tasks (job and devices already tried) that a device
    /// can take now, and that device.
    pub fn first<'t>(
        &self,
        tasks: impl Iterator<Item = (Job, &'t [usize])>,
        elapsed: impl Fn(Instant) -> Duration,
    ) -> Option<(usize, usize)> {
        // With every device busy nothing can start, however many tasks wait.
        if self.running.iter().all(Option::is_some) {
            return None;
        }
        // Tasks that look alike get the same answer. A refusal stays one as
        // time passes, so ask only once for each kind.
        let mut refused = HashSet::new();
        tasks.enumerate().find_map(|(at, (job, tried))| {
            let kind = (
                (job.class, job.rows, job.cols, job.tolerance.to_bits()),
                (job.preferred == Route::Gpu, job.flexible, tried),
            );
            if !refused.insert(kind) {
                return None;
            }
            self.choose(job, tried, &elapsed).map(|w| (at, w))
        })
    }

    pub fn choose(
        &self,
        job: Job,
        tried: &[usize],
        elapsed: impl Fn(Instant) -> Duration,
    ) -> Option<usize> {
        let model = self.model;
        // A search through the timing history for each preferred device: only
        // done if an idle device of the other kind makes it matter.
        let known = OnceCell::new();
        let known = || {
            *known.get_or_init(|| {
                !self.auto
                    || !tried.is_empty()
                    || self
                        .devices
                        .iter()
                        .filter(|d| d.route == job.preferred)
                        .all(|d| model.cost(job, *d).is_some())
            })
        };
        let eligible = |i: usize| {
            !tried.contains(&i)
                && (self.devices[i].route == job.preferred
                    || self.active
                        && job.flexible
                        && known()
                        && (!self.auto
                            || !tried.is_empty()
                            || model.cost(job, self.devices[i]).is_some()
                            || self.devices.iter().all(|d| d.route != job.preferred)))
        };
        let idle = (0..self.devices.len()).filter(|&i| self.running[i].is_none() && eligible(i));
        let ordinary = idle
            .clone()
            .min_by_key(|&i| self.devices[i].route != job.preferred)?;
        if !self.active {
            return Some(ordinary);
        }

        let mut winner = ordinary;
        let Some(mut best) = model.cost(job, self.devices[winner]) else {
            return Some(ordinary);
        };
        for i in idle {
            if let Some(cost) = model.cost(job, self.devices[i]) {
                if cost < best.mul_f64(0.9) {
                    best = cost;
                    winner = i;
                }
            }
        }
        // Avoid assigning a slow worker the last chunk if a much faster
        // teammate could finish it sooner, even after its current batch.
        let limit = best.mul_f64(0.9);
        let ahead = self.ahead.min(u32::MAX as usize) as u32;
        for (i, busy) in self.running.iter().enumerate() {
            let Some((running, count, start)) = busy else {
                continue;
            };
            if !eligible(i) {
                continue;
            }
            let Some(b) = model.cost(job, self.devices[i]) else {
                continue;
            };
            // If the queue behind it is already too long, its current batch
            // need not be looked up.
            let queue = b.saturating_mul(ahead);
            if queue >= limit {
                continue;
            }
            if let Some(a) = model.cost(*running, self.devices[i]) {
                let wait = a
                    .saturating_mul(*count as u32)
                    .saturating_sub(elapsed(*start));
                if wait.saturating_add(queue) < limit {
                    return None;
                }
            }
        }
        Some(winner)
    }
}

struct Dispatch<'a, 's> {
    started: Instant,
    sink: Option<&'a mut super::Sink<'s>>,
    manager: &'a mut Manager,
    plan: &'a mut Plan,
    tasks: &'a [Task],
    devices: &'a [Device],
    active: bool,
    auto: bool,
    stats: &'a mut Stats,
    pool: Pool,
    running: Vec<Option<(Job, usize, Instant)>>,
    supervising: Vec<bool>,
    roster: Roster,
    waiting: super::plan::Ready,
    checking: VecDeque<(Packet, Duty)>,
    prepared: Vec<Packet>,
    delayed: Vec<(Instant, usize)>,
    blocked_since: std::collections::HashMap<usize, super::cluster::Wait>,
    outstanding: usize,
    reserved: usize,
    done: usize,
}

impl Dispatch<'_, '_> {
    fn drive(&mut self) -> Result<(), &'static str> {
        for (i, node) in self.plan.nodes.iter().enumerate() {
            if node.missing == 0 {
                self.plan.queue(i, &mut self.waiting);
            }
        }
        while self.done < self.plan.nodes.len() {
            let now = Instant::now();
            self.delayed.retain(|&(due, id)| {
                if due <= now {
                    self.plan.queue(id, &mut self.waiting);
                }
                due > now
            });
            self.staffing();
            self.send_supervisors()?;
            self.send_workers()?;
            let event = if let Some(due) = self.delayed.iter().map(|x| x.0).min() {
                match self
                    .pool
                    .events
                    .recv_timeout(due.saturating_duration_since(Instant::now()))
                {
                    Ok(e) => e,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(_) => return Err("workers stopped"),
                }
            } else {
                if self.running.iter().all(Option::is_none) && !self.supervising.contains(&true) {
                    return Err("no eligible worker");
                }
                self.pool.events.recv().map_err(|_| "workers stopped")?
            };
            match event {
                Event::Failed(s) => return Err(s),
                Event::Finished(worker, time, packets, answers, trace) => {
                    for (name, t) in trace {
                        let entry = self.stats.operations.entry(name).or_default();
                        entry.calls += t.calls;
                        entry.elapsed += t.elapsed;
                    }
                    self.running[worker] = None;
                    let count = packets.len();
                    match answers {
                        Ok(outputs) if outputs.len() == count => {
                            for (packet, output) in packets.into_iter().zip(outputs) {
                                self.stats.transferred =
                                    self.stats.transferred.saturating_add(output.transferred);
                                self.checking.push_back((
                                    packet,
                                    Duty::Check(worker, time / count as u32, output),
                                ));
                            }
                        }
                        failure => {
                            let error = failure.err().unwrap_or("wrong worker batch size");
                            for packet in packets {
                                self.retry(packet, error)?;
                            }
                        }
                    }
                }
                Event::Processed(slot, packet, outcome) => {
                    self.supervising[slot] = false;
                    self.process(packet, outcome?)?;
                }
            }
        }
        self.stats.helpers_released += self.roster.active - self.roster.base;
        Ok(())
    }

    fn process(&mut self, packet: Packet, outcome: Outcome) -> Result<(), &'static str> {
        let id = packet.id;
        let answer = match outcome {
            Outcome::Peer => {
                let now = Instant::now();
                let wait = self
                    .blocked_since
                    .entry(id)
                    .or_insert_with(|| super::cluster::Wait::new(now, id));
                let due = wait.next(now, self.manager.peer_timeout).map_err(|error| {
                    let dir = self.manager.directory.as_deref().unwrap_or("".as_ref());
                    lease::blocked(error, &storage::path(dir, packet.job.key()))
                })?;
                self.stats.peer_deferrals += 1;
                self.reserved -= packet.job.bytes().unwrap();
                self.outstanding -= 1;
                self.delayed.push((due, id));
                return Ok(());
            }
            Outcome::Claimed => {
                self.prepared.push(packet);
                return Ok(());
            }
            Outcome::Retry => return self.retry(packet, "answer rejected"),
            Outcome::Memory(a) => {
                self.stats.memory_hits += 1;
                a
            }
            Outcome::Disk(a) => {
                self.stats.disk_hits += 1;
                a
            }
            Outcome::Computed(a, w, time) => {
                self.manager.model.record(packet.job, self.devices[w], time);
                if self.devices[w].route == Route::Gpu {
                    self.stats.gpu += 1;
                } else {
                    self.stats.cpu += 1;
                }
                a
            }
        };
        if self.manager.capture_demand {
            let accepted = self.started.elapsed();
            for &i in &packet.consumers {
                self.stats.demand.push(super::Demand {
                    task: i,
                    id: packet.job.id,
                    team: self.tasks[i].team,
                    leaf: self.tasks[i].needs.is_empty(),
                    accepted,
                });
            }
        }
        if let Some(emit) = &mut self.sink {
            for &i in &packet.consumers {
                emit(i, &answer)?;
            }
        }
        if self.active {
            self.manager
                .cache
                .retain(packet.job, answer.clone(), self.manager.limit);
            self.roster.completed(
                id,
                self.plan,
                self.tasks,
                self.supervising.len(),
                self.stats,
            );
        }
        self.plan.publish(id, answer, &mut self.waiting);
        self.reserved -= packet.job.bytes().unwrap();
        self.outstanding -= 1;
        self.done += 1;
        Ok(())
    }

    fn retry(&mut self, packet: Packet, error: &'static str) -> Result<(), &'static str> {
        self.stats.failed_attempts += 1;
        if !self.active
            || !packet.job.flexible
            || self.plan.nodes[packet.id].attempts.len() >= self.devices.len()
        {
            return Err(error);
        }
        self.prepared.push(packet);
        Ok(())
    }

    // Only increase staffing for a sustained paperwork queue. A long-running
    // kernel with no waiting paperwork never triggers an extra supervisor.
    fn staffing(&mut self) {
        if !self.active {
            return;
        }
        let loaders = if self.manager.directory.is_some() {
            self.waiting.len().min(2 * self.devices.len())
        } else {
            0
        };
        self.roster
            .adjust(self.checking.len() + loaders, &self.supervising, self.stats);
    }

    fn send_supervisors(&mut self) -> Result<(), &'static str> {
        // In a shared queue don't hoard a large batch of leases while a
        // peer is idle. Leave room for one prefetch per local worker.
        let depth = if self.plan.partition.is_some() {
            1
        } else {
            self.manager.max_batch.min(64)
        };
        let window = self.devices.len().saturating_mul(depth).saturating_mul(2);
        // A known cache miss needs no inspection or I/O. Put it straight
        // into the device queue, so even the first batch can share an upload.
        let mut idle = (0..self.roster.active)
            .filter(|&i| !self.supervising[i])
            .collect::<Vec<_>>();
        while !idle.is_empty()
            || (self.manager.directory.is_none() && self.manager.cache.ready.is_empty())
        {
            let duty = if !idle.is_empty() && !self.checking.is_empty() {
                self.checking.pop_front().unwrap()
            } else if !self.waiting.is_empty() && self.outstanding < window {
                let priority = self.waiting.pop().unwrap();
                let std::cmp::Reverse(id) = priority.4;
                let bytes = self.plan.nodes[id].job.bytes().unwrap();
                if self.manager.max_in_flight_bytes - self.reserved < bytes {
                    self.waiting.push(priority);
                    break;
                }
                self.reserved += bytes;
                self.stats.peak_in_flight_bytes =
                    self.stats.peak_in_flight_bytes.max(self.reserved);
                let node = &self.plan.nodes[id];
                let key = node.job.key();
                let cache = &mut self.manager.cache;
                let cached = if self.active {
                    cache.ready.iter().position(|(k, _)| *k == key).map(|i| {
                        let (_, answer) = cache.ready.remove(i).unwrap();
                        cache.bytes -= node.job.bytes().unwrap();
                        answer
                    })
                } else {
                    None
                };

                self.outstanding += 1;
                let packet = Packet {
                    id,
                    job: node.job,
                    consumers: node.consumers.clone(),
                    lease: None,
                };
                if !self.active || (cached.is_none() && self.manager.directory.is_none()) {
                    self.prepared.push(packet);
                    continue;
                }
                if self.running.iter().any(Option::is_some) {
                    self.stats.prefetched += 1;
                }
                (packet, Duty::Prepare(cached))
            } else {
                break;
            };
            let primary = idle
                .iter()
                .position(|&s| self.roster.owns(s, duty.0.id))
                .unwrap_or(0);
            let slot = idle.swap_remove(primary);
            self.supervising[slot] = true;
            self.pool.supervise[slot]
                .send(duty)
                .map_err(|_| "supervisor stopped")?;
        }
        Ok(())
    }

    fn state(&self) -> State<'_> {
        State {
            model: &self.manager.model,
            devices: self.devices,
            running: &self.running,
            active: self.active,
            auto: self.auto,
            ahead: self.prepared.len().saturating_add(self.waiting.len()),
        }
    }

    fn choose(&self, p: &Packet) -> Option<usize> {
        let tried = &self.plan.nodes[p.id].attempts;
        self.state().choose(p.job, tried, |start| start.elapsed())
    }

    fn send_workers(&mut self) -> Result<(), &'static str> {
        while let Some((first, w)) = self.state().first(
            self.prepared
                .iter()
                .map(|p| (p.job, &self.plan.nodes[p.id].attempts[..])),
            |start| start.elapsed(),
        ) {
            let head = self.prepared.remove(first);
            let task = &self.tasks[self.plan.nodes[head.id].original];
            let j = head.job;
            let mut packets = vec![head];
            if self.active && task.group.is_some() {
                let available = self.running.iter().filter(|w| w.is_none()).count();
                let target = (1 + self.prepared.len())
                    .div_ceil(available)
                    .min(self.manager.max_batch);
                let mut i = 0;
                while packets.len() < target && i < self.prepared.len() {
                    let p = &self.prepared[i];
                    let next = &self.tasks[self.plan.nodes[p.id].original];
                    if next.group == task.group
                        && p.job.class == j.class
                        && p.job.rows == j.rows
                        && p.job.cols == j.cols
                        && p.job.tolerance == j.tolerance
                        && self.choose(p) == Some(w)
                    {
                        packets.push(self.prepared.remove(i));
                    } else {
                        i += 1;
                    }
                }
            }
            let mut inputs = Vec::new();
            for p in &packets {
                self.plan.nodes[p.id].attempts.push(w);
                let n = &self.plan.nodes[p.id];
                inputs.push(Work {
                    index: n.original,
                    parents: n
                        .parents
                        .iter()
                        .map(|&id| self.plan.nodes[id].answer.as_ref().unwrap().clone())
                        .collect(),
                });
            }
            self.stats.batches += 1;
            self.running[w] = Some((j, packets.len(), Instant::now()));
            self.pool.compute[w]
                .send((packets, inputs))
                .map_err(|_| "worker stopped")?;
        }
        Ok(())
    }
}
