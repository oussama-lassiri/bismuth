use super::{Duration, Stats};
use std::io::{self, Write};

#[derive(Debug)]
pub struct Demand {
    /// Index before merging; in a campaign this is an internal task number.
    pub task: usize,
    pub team: u64,
    pub id: [u8; 32],
    pub leaf: bool,
    /// Elapsed since dispatch started, including dependencies and checking.
    pub accepted: Duration,
}

impl Stats {
    /// Demand only: no inferred stage timings. All tasks were submitted
    /// together. Use a single granularity; campaign leaves are solve strips.
    /// The common time origin is entry to the manager scheduler.
    pub fn write_demand(
        &self,
        mut out: impl Write,
        select: impl Fn(&Demand) -> bool,
    ) -> io::Result<()> {
        writeln!(out, "stage,start_ns,end_ns,team,work_id,status")?;
        writeln!(out, "run,0,{},,manager,ok", self.elapsed.as_nanos().max(1))?;
        for entry in self.demand.iter().filter(|d| select(d)) {
            write!(
                out,
                "request,0,{},{},",
                entry.accepted.as_nanos().max(1),
                entry.team
            )?;
            for byte in entry.id {
                write!(out, "{byte:02x}")?;
            }
            writeln!(out, ",ok")?;
        }
        Ok(())
    }
}
