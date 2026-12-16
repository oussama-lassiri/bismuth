//! A small typed expression builder. Names leaves by exact bytes and derives
//! shared subexpressions from their ordered operands, not from caller labels.
use super::{digest, Delivery, Device, Job, Manager, Manifest, Mode, Output, Route, Task, Work};
use crate::{zgemm, CTranspose, Layout};

type Z = [f64; 2];

enum Op<'a> {
    Input(&'a [Z]),
    Add,
    Product,
    Select(Vec<usize>, Vec<usize>),
}

#[derive(Default)]
pub struct Matrices<'a> {
    tasks: Vec<Task>,
    ops: Vec<Op<'a>>,
}

impl<'a> Matrices<'a> {
    fn push(&mut self, team: u64, job: Job, needs: Vec<usize>, op: Op<'a>) -> usize {
        let mut task = Task::new(job, team);
        task.needs = needs;
        self.tasks.push(task);
        self.ops.push(op);
        self.tasks.len() - 1
    }

    fn get(&self, i: usize) -> Result<Job, &'static str> {
        self.tasks.get(i).map(|t| t.job).ok_or("unknown matrix")
    }

    pub fn input(
        &mut self,
        team: u64,
        rows: usize,
        cols: usize,
        x: &'a [Z],
    ) -> Result<usize, &'static str> {
        if x.is_empty() || rows.checked_mul(cols) != Some(x.len()) {
            return Err("invalid matrix dimensions");
        }
        let mut m = Manifest::default();
        m.update(b"matrix/v1");
        for v in x.iter().flatten() {
            m.update(&v.to_le_bytes());
        }
        let job = Job {
            id: m.finish(),
            rows,
            cols,
            tolerance: 0.,
            class: 1,
            preferred: Route::Cpu,
            flexible: false,
        };
        Ok(self.push(team, job, vec![], Op::Input(x)))
    }

    /// Left to right, exactly as requested. No floating-point reordering.
    pub fn sum(&mut self, team: u64, terms: &[usize]) -> Result<usize, &'static str> {
        let (&first, rest) = terms.split_first().ok_or("empty sum")?;
        let shape = self.get(first)?;
        for &term in rest {
            let b = self.get(term)?;
            if b.rows != shape.rows || b.cols != shape.cols {
                return Err("sum size mismatch");
            }
        }
        let mut last = first;
        for &term in rest {
            let job = Job {
                id: digest(b"add/v1"),
                class: 2,
                ..shape
            };
            last = self.push(team, job, vec![last, term], Op::Add);
        }
        Ok(last)
    }

    pub fn product(&mut self, team: u64, a: usize, b: usize) -> Result<usize, &'static str> {
        let left = self.get(a)?;
        let right = self.get(b)?;
        if left.cols != right.rows {
            return Err("product size mismatch");
        }
        let job = Job {
            id: digest(b"zgemm/v1"),
            cols: right.cols,
            class: 3,
            ..left
        };
        Ok(self.push(team, job, vec![a, b], Op::Product))
    }

    pub fn select(
        &mut self,
        team: u64,
        input: usize,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<usize, &'static str> {
        let parent = self.get(input)?;
        if rows.is_empty()
            || cols.is_empty()
            || rows.iter().any(|&r| r >= parent.rows)
            || cols.iter().any(|&c| c >= parent.cols)
        {
            return Err("invalid selection");
        }
        let mut m = Manifest::default();
        m.update(b"select/v1");
        for &i in rows.iter().chain(cols) {
            m.update(&(i as u64).to_le_bytes());
        }
        let job = Job {
            id: m.finish(),
            rows: rows.len(),
            cols: cols.len(),
            class: 4,
            ..parent
        };
        Ok(self.push(
            team,
            job,
            vec![input],
            Op::Select(rows.to_vec(), cols.to_vec()),
        ))
    }

    fn compute(&self, w: &Work) -> Result<Output, &'static str> {
        let values = match &self.ops[w.index] {
            Op::Input(x) => x.to_vec(),
            Op::Add => w.parents[0]
                .view()
                .2
                .iter()
                .zip(w.parents[1].view().2)
                .map(|(a, b)| [a[0] + b[0], a[1] + b[1]])
                .collect(),
            Op::Product => {
                let (m, k, a) = w.parents[0].view();
                let (_, n, b) = w.parents[1].view();
                let mut out = vec![[0.; 2]; m * n];
                zgemm(
                    Layout::ColMajor,
                    CTranspose::NoTrans,
                    CTranspose::NoTrans,
                    m,
                    n,
                    k,
                    [1., 0.],
                    a,
                    m,
                    b,
                    k,
                    [0., 0.],
                    &mut out,
                    m,
                );
                out
            }
            Op::Select(rows, cols) => w.parents[0].select(rows, cols)?,
        };
        Ok(Output {
            values,
            transferred: 0,
        })
    }

    pub fn run(
        &self,
        manager: &mut Manager,
        mode: Mode,
        inspect: impl Fn(usize, &[[f64; 2]]) -> bool + Sync,
    ) -> Result<Delivery, &'static str> {
        manager.run(
            mode,
            &self.tasks,
            &[Device::cpu(0)],
            |_| Ok(|batch: &[Work]| batch.iter().map(|w| self.compute(w)).collect()),
            |i, table| inspect(i, table.view().2),
        )
    }
}
