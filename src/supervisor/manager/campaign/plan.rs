use super::*;

pub(super) enum Op<'a> {
    Solve(Strip),
    Gather(Option<usize>),
    Contract(&'a [MesonOp<'a>], &'a [MesonOp<'a>]),
}

impl Op<'_> {
    pub(super) fn finish(
        &self,
        w: &Work,
        s: &Series,
        scratch: &mut Vec<[f64; 2]>,
    ) -> Result<Output, &'static str> {
        let lt = s.op.lat.dims[0];
        let n = 4 * s.vectors;
        let values = match self {
            Self::Gather(sink) => {
                let range = sink.map_or(0..lt, |t| t..t + 1);
                let mut out = Vec::with_capacity(range.len() * n * n);
                for t in range {
                    for strip in &w.parents {
                        let data = strip.view().2;
                        let size = data.len() / lt;
                        out.extend_from_slice(&data[size * t..size * (t + 1)]);
                    }
                }
                out
            }
            Self::Contract(sink, source) => {
                let mut values = vec![[f64::NAN; 2]; sink.len() * source.len()];
                meson_correlators(
                    n,
                    sink,
                    source,
                    w.parents[0].view().2,
                    w.parents[1].view().2,
                    scratch,
                    &mut values,
                );
                values
            }
            Self::Solve(_) => return Err("unexpected solve"),
        };
        Ok(Output {
            values,
            transferred: 0,
        })
    }
}

#[derive(Default)]
pub(super) struct Graph<'a> {
    pub tasks: Vec<Task>,
    pub ops: Vec<Op<'a>>,
    pub final_index: Vec<Option<usize>>,
}

impl<'a> Graph<'a> {
    fn push(&mut self, team: u64, job: Job, op: Op<'a>, needs: Vec<usize>) -> usize {
        let id = self.tasks.len();
        let mut task = Task::new(job, team);
        task.needs = needs;
        self.tasks.push(task);
        self.ops.push(op);
        self.final_index.push(None);
        id
    }

    pub fn build(c: &Campaign, requests: &[Request<'a>], job: Job) -> Result<Self, &'static str> {
        let mut graph = Self::default();
        let s = &c.series;
        let n = 4 * s.vectors;
        let lt = s.op.lat.dims[0];
        let cpu = Job {
            preferred: Route::Cpu,
            flexible: false,
            ..job
        };
        let mut common = Manifest::default();
        common.update(b"strip/v1");
        common.update(&c.id);
        common.update(&job.id);
        for (i, &request) in requests.iter().enumerate() {
            let mut gather = |team, start: usize, end: Option<usize>| {
                if start >= lt || end.is_some_and(|t| t >= lt) {
                    return Err("invalid time slice");
                }
                let mut parts = Vec::new();
                for first in (0..n).step_by(s.batch) {
                    let strip = Strip {
                        start,
                        first,
                        count: (n - first).min(s.batch),
                    };
                    let mut m = common.clone();
                    m.update(&(start as u64).to_le_bytes());
                    m.update(&(first as u64).to_le_bytes());
                    parts.push(graph.push(
                        team,
                        Job {
                            id: m.finish(),
                            rows: strip.len(s),
                            cols: 1,
                            ..job
                        },
                        Op::Solve(strip),
                        vec![],
                    ));
                }
                let mut m = Manifest::default();
                m.update(b"gather/v1");
                m.update(&(end.unwrap_or(lt) as u64).to_le_bytes());
                let (rows, cols) = if end.is_some() {
                    (n, n)
                } else {
                    (lt * n * n, 1)
                };
                Ok(graph.push(
                    team,
                    Job {
                        id: m.finish(),
                        rows,
                        cols,
                        class: 0x47415448,
                        ..cpu
                    },
                    Op::Gather(end),
                    parts,
                ))
            };
            let index = match request {
                Request::Slice { team, start } => gather(team, start, None)?,
                Request::Sink { team, start, end } => gather(team, start, Some(end))?,
                Request::Connected {
                    team,
                    start,
                    end,
                    sink,
                    source,
                } => {
                    let id = identity::operators(n, [sink, source])?;
                    let needs = vec![
                        gather(team, start, Some(end))?,
                        gather(team, end, Some(start))?,
                    ];
                    graph.push(
                        team,
                        Job {
                            id,
                            rows: sink.len(),
                            cols: source.len(),
                            class: 0x4d45534f,
                            ..cpu
                        },
                        Op::Contract(sink, source),
                        needs,
                    )
                }
            };
            graph.final_index[index] = Some(i);
        }
        Ok(graph)
    }
}
