//! Optional continuous, bounded input from independent requesters.
//! All workers use the same operation catalog keyed by Task.job.id.
use super::{Batch, Device, Manager, MesonTable, Mode, Report, Stats, Task, Work};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::{Duration, Instant};

type Reply = Result<Vec<Report>, &'static str>;

struct Request {
    tasks: Vec<Task>,
    reply: mpsc::Sender<Reply>,
}

#[derive(Clone)]
pub struct Department(SyncSender<Request>);
pub struct Inbox(Receiver<Request>);

/// The queue applies backpressure instead of accumulating unlimited projects.
pub fn inbox(capacity: usize) -> (Department, Inbox) {
    let (send, recv) = mpsc::sync_channel(capacity);
    (Department(send), Inbox(recv))
}

impl Department {
    /// Parent indices are local to this submission. Submit one without
    /// waiting for the previous reply to allow overlap.
    pub fn submit(&self, tasks: Vec<Task>) -> Result<Receiver<Reply>, &'static str> {
        if tasks.is_empty()
            || tasks
                .iter()
                .enumerate()
                .any(|(i, t)| t.needs.iter().any(|&p| p >= i))
        {
            return Err("invalid department plan");
        }
        let (reply, rx) = mpsc::channel();
        self.0
            .send(Request { tasks, reply })
            .map_err(|_| "manager stopped")?;
        Ok(rx)
    }
}

impl Manager {
    /// Serve until every Department handle is dropped. One transaction per
    /// gathered group: if a shared prerequisite fails, nobody gets a partial
    /// report. A request with a task that cannot run is answered alone, with its
    /// error, and is not gathered. A bad group does not end the service. Zero delay drains only
    /// submissions already waiting. No work occurs while the inbox is empty.
    /// Unusable devices or caps end the service at once, before anything is received.
    #[allow(clippy::too_many_arguments)]
    pub fn serve<F>(
        &mut self,
        inbox: Inbox,
        mode: Mode,
        devices: &[Device],
        max_requests: usize,
        delay: Duration,
        initialize: impl Fn(Device) -> Result<F, &'static str> + Sync,
        inspect: impl Fn(&Task, &MesonTable) -> bool + Sync,
        mut on_delivery: impl FnMut(&Stats),
    ) -> Result<(), &'static str>
    where
        F: FnMut(&[Task], &[Work]) -> Batch,
    {
        if max_requests == 0 {
            return Err("empty gathering limit");
        }
        self.resources(devices)?;
        while let Ok(first) = inbox.0.recv() {
            let start = Instant::now();
            let mut requests = vec![first];
            while requests.len() < max_requests {
                let Some(next) = (if delay.is_zero() {
                    inbox.0.try_recv().ok()
                } else if let Some(left) = delay.checked_sub(start.elapsed()) {
                    inbox.0.recv_timeout(left).ok()
                } else {
                    None
                }) else {
                    break;
                };
                requests.push(next);
            }
            let mut tasks = Vec::new();
            let mut replies = Vec::new();
            for mut request in requests {
                // A request that cannot run as a whole must not fail those gathered with it.
                if let Err(error) = self.admit(mode, &request.tasks, devices) {
                    let _ = request.reply.send(Err(error));
                    continue;
                }
                let offset = tasks.len();
                let mut consumed = vec![false; request.tasks.len()];
                for t in &mut request.tasks {
                    for p in &mut t.needs {
                        consumed[*p] = true;
                        *p += offset;
                    }
                }
                let count = request
                    .tasks
                    .iter()
                    .zip(consumed)
                    .filter(|(t, c)| t.deliver || !c)
                    .count();
                replies.push((request.reply, count));
                tasks.append(&mut request.tasks);
            }
            if replies.is_empty() {
                continue;
            }
            let catalog = &tasks;
            let delivery = self.run(
                mode,
                catalog,
                devices,
                |device| {
                    let mut worker = initialize(device)?;
                    Ok(move |batch: &[Work]| worker(catalog, batch))
                },
                |i, table| inspect(&catalog[i], table),
            );
            match delivery {
                Ok(d) => {
                    let mut answers = d.reports.into_iter();
                    for (reply, count) in replies {
                        let _ = reply.send(Ok(answers.by_ref().take(count).collect()));
                    }
                    on_delivery(&d.stats);
                }
                Err(error) => {
                    for (reply, _) in replies {
                        let _ = reply.send(Err(error));
                    }
                }
            }
        }
        Ok(())
    }
}
