# Bismuth: the project guide

**Project guide · Numerical computing and lattice physics**

We want to give researchers the same trustworthy answers in less time. Bismuth started as a Rust library for calculations with large tables of numbers. We are now testing how to use it for particle physics, and how to organize a whole job so different teams do not pay twice for the same calculation.

## Where we stand

| Question | What the evidence says |
|---|---|
| Can we beat openQCD on the same CPUs? | In the test of 20 December, yes. A new CPU solver was faster than the fastest openQCD setting in all four jobs and every round. It needed 44% to 51% of openQCD's time for 32 inputs with setup. On Light the long-run figure is 68%. The jobs ran between two and four openQCD settings each. Until 17 December the answer was no: our best matched Light run took 17% longer. The new solver is a patch and is not merged. |
| Can we beat QUDA on an A100 GPU? | In the test of 20 December, yes, on fields we generated. Our GPU solver finished an 800-input report in about 34% of the time of the fastest QUDA setting we found, in all three cases. The bar was below 50%. The research group's own fields and software were not raced. |
| Does the manager help? | Yes, on generated workloads with repeats. Twelve requests for six distinct reports took about half the time. |
| Can we shorten a particular 30-day research run? | We do not have its full time breakdown. Our tests use generated inputs, not the research group's complete workload. |

**Updated 20 December 2026.** The first two rows now give the final race. Its record, limits and kits are in [the results of 20 December](comparisons/em1/final-20261220/results-final-20261220/RESULTS.md) and the [research report](research-report/Bismuth-Research-Report.pdf). Sections 3 to 6 below still describe 17 December.

> **Priority:** speed up fresh solves. Keep the manager optional until real requests show how often work repeats. Keeping data near the GPU workers also helped fresh calculations.

## Reading map

1. **The office building** — who does the work and where the numbers live.
2. **The physics order** — what a researcher actually needs.
3. **The neighboring buildings** — what our competitors do differently.
4. **The CPU scorecard** — how the gap changed and what is still missing.
5. **The supervisor and manager** — what they can change and what they cannot.
6. **Where to spend the next hour** — how to decide what to improve.

For build instructions, working code examples, file formats, tests and measurement rules, use the [technical manual](BISMUTH_TECHNICAL.md). The separate [dated runbook](RUNBOOK-2026-12-17.md) contains the cluster commands.

---

# 1 · The office building

Imagine a company with thousands of similar orders. Each order needs calculations, checks and a signed report. The company pays for the time from the first request to the last correct delivery. An employee waiting for paperwork still costs time.

| Place in the building | Computer equivalent | What happens there |
|---|---|---|
| Reception | The application | Describes the order, the inputs and the required accuracy. |
| First floor | GPU | Many workers follow the same instructions on different pieces of a large calculation. |
| Second floor | CPU | Smaller teams handle decisions, irregular work, preparation and checks. They can also do the mathematics themselves. |
| Desk and nearby shelf | Registers and cache | Tiny, fast storage for the numbers needed right now. A trip back to the filing room costs more. |
| Main filing room | RAM | Holds the working files used by the CPU. Access can be faster from some desks than others. |
| First-floor filing room | GPU memory | Keeps large working sets next to the GPU workers. Copies to and from the CPU take time. |
| Archive | Disk or shared storage | Keeps approved work for later. Reading, checking and writing it all cost time. |
| Building allocation office | Slurm on PLEIADES | Decides which machines we may use and when. Bismuth cannot override it. |

## Why more desks can make things slower

Suppose 64 people are working from a single filing room. They may spend more time fetching folders than doing arithmetic. Two teams of 32 with separate orders can finish sooner. On PLEIADES this helped, but it changed both the size of each order and where people worked. We cannot credit the filing room alone.

**Two different kinds of memory:** hardware cache keeps nearby numbers automatically. Bismuth's optional report store keeps a finished answer deliberately. A cache miss usually costs time. A wrong report match can change the science.

---

# 2 · The physics order

Researchers want to study how particles made of quarks behave. The computer represents space and time as a grid. For one snapshot of the surrounding field, a researcher asks: if we start with a particular pattern here, what response do we get elsewhere?

## From one snapshot to a report

1. **Prepare the background.** A physics simulation generates snapshots of the field connecting neighboring grid points. Our comparison starts with a generated example. It does not time the research group's full snapshot production.
2. **Choose the patterns.** Instead of keeping every possible spatial detail, the research workflow uses a smaller set of important shapes. Our large rehearsal uses 200 artificial patterns, not the group's measured shapes.
3. **Solve the equations.** Start with a guess, calculate how wrong it is, correct it and repeat. One starting question is called a source, or RHS. Different questions can use the same background.
4. **Summarize the responses.** Project the answers onto those patterns. The resulting reusable table is called a perambulator. This is like keeping a standardized report instead of every working paper.
5. **Compare measurements.** Our restricted example combines 21 choices at one end with 21 at the other: 441 entries. A researcher may later need only a few rows or columns.
6. **Interpret the data.** The full research study also needs other contributions, many snapshots and statistical analysis. A fast connected table does not complete that study.

## Why the work gets so large

For the example grid, **48 time positions × 24 × 24 × 24 spatial positions = 663,552 grid points**. At a single starting time, 200 patterns × 4 spin choices give 800 questions. Doing all 48 starting times would mean 38,400 solves per snapshot and mass setting.

**Charm** and **Light** name two test settings for the quark mass. In these tests the lighter case usually needs more rounds of correction. **Em1** in the CPU scorecard matches one parameter of the reference study. Matching a grid size or parameter does not reproduce a physical data set.

---

# 3 · The neighboring buildings

We need to compare the same order, on the same equipment, with the same quality checks. A delivery van beating someone on foot does not tell us who organized the office better.

| Neighbor | What they specialize in | Fair question |
|---|---|---|
| OpenBLAS and Intel oneMKL | Standard calculations on dense tables using CPUs | Can Bismuth complete the same operation on the same cores? |
| NVIDIA cuBLAS | Dense table calculations on GPUs | Can we save time across several operations, including moving the numbers? |
| openQCD | Lattice physics, including CPU equation solving | Can we solve the same sources on the same CPU allocation? |
| QUDA | Lattice calculations on GPUs | Can we solve the same sources on one A100, including a fair account of preparation? |

## Why openQCD is difficult to beat

The tested openQCD method breaks the grid into neighborhoods. Teams correct local errors several times before combining their work. Its **deflated** version first finds patterns that are expensive to correct. Building that shortcut costs time, so it can help a difficult run and lose on a short one.

Our regular method works on several questions together. It shares background data, but repeated passes through large arrays and checks still cost time. Our experimental method also works in neighborhoods, lets related questions share corrections and can use a smaller version of the problem. The extra preparation has to earn its keep.

## Which work is worth saving?

In one local test of **new** work, solving accounted for 80% of solve-plus-summary time for Charm and 95% for Light. For **saved** work, the equations were already solved: repeating a table or even part of it was avoidable. The two situations call for different improvements.

> If a step takes one minute out of a hundred, even eliminating it saves only one minute. The early estimate of about 1% for tables applies to one modeled fresh workload. It is not a measurement of the group's 30 days.

Evidence: [local workload measurements, row 246](BENCHLOG.md) and [scientific scope](comparisons/em1/buw5/SCIENCE.md).

---

# 4 · The CPU scorecard

The first comparison on PLEIADES showed a large gap. Across 16 Charm and 16 Light questions, our original code took about **165 seconds** against **22 seconds** for openQCD. That is where the often-quoted 7.5× gap came from. It was one run, not a universal score.

We split preparation and checking among workers, reduced repeated copying, and tried two teams of 32 people instead of one team of 64. In the later direct tests, the gap was closer to **2×**. The test size and competitors' settings changed too, so this is not a single before-and-after speed measurement.

## Direct comparison · CPU259

Seconds to finish 32 questions on 64 CPU cores. Lower is better. Each figure is the middle of three runs and includes the preparation specific to that method. Common file handling and extra independent checks are outside the clock.

| Case | Bismuth | openQCD | Goal: 10% less time than openQCD |
|---|---:|---:|---:|
| Light | 74.29 s | 38.48 s | 34.63 s |
| Em1 setting | 33.05 s | 17.88 s | 16.09 s |
| Charm | 14.13 s | 6.73 s | 6.05 s |

<!-- cpu-chart -->

## What the follow-up settled

The earlier placement test cut one method's time by 47%. The CPU261 follow-up put it and openQCD on the **same machine**. Bismuth took **45.10 seconds** against **38.55** for openQCD. We lost all three rounds, but used 39.4% less time than our own regular batch method in this comparison.

We need to cut another 6.55 seconds to draw level or 10.40 seconds to beat openQCD by 10% on this Light test. These results do not update the other two cases.

---

# 5 · The supervisor and the manager

Suppose departments A and B request the same four reports. Department C requests two of those reports and two new ones. The old office processes twelve orders. The manager sees **six distinct reports**. It can calculate six, check each delivery and still hand out all twelve.

## Who decides what?

- **The supervisor** watches how long work takes, looks for a previously approved answer, checks the result and hands it to the requester.
- **The manager** looks across departments. Identical work lists can share a lead supervisor. Partly overlapping lists share only the matching steps. Work needed by several other tasks can move up the queue.
- **Extra help** goes to a growing pile of paperwork. Two consecutive checks showing too much waiting work can add a helper. Three quiet checks can release one. More inspectors will not make a single slow GPU calculation finish sooner.
- **The workers** do the arithmetic. The manager can choose between available CPU and GPU teams for suitable work. It does not have to keep everyone busy if that would delay the last delivery.

## What happened on the local RTX 5080?

| Test | Ordinary approach | With the change |
|---|---:|---:|
| One report, less back-and-forth | 46.93 ms | 46.23 ms |
| Two identical reports, reuse the first | 88.23 ms | 47.05 ms |
| Twelve requests, six distinct starts | 251.52 ms | 125.95 ms |
| Checking-heavy example, one vs up to four inspectors | 17.70 ms | 5.38 ms |

Each row compares like work within its own test. These are small generated examples. In the twelve-request case the manager left **all six calculations on the GPU**. The test deliberately repeated half the requests. It does not isolate a speedup for unique work. Preparation to learn device speeds was timed separately.

On the **A100**, the larger of the two small examples also finished about twice as fast with repeated orders (327.49 → 159.51 ms). By contrast, keeping 200 patterns in GPU memory saved 38.1% for Charm and 8.9% for Light on a different test, without needing duplicate orders.

**New experimental path:** Two departments can now order different reports and still share the calculation underneath. The manager splits a big job into smaller bundles, keeps the same reference material at each GPU desk, and reviews how many supervisors are still needed as work finishes. Participating machines can share checked work through a private folder. [How to run it](comparisons/supervisor/MANAGER.md).

> The manager is optional software inside Bismuth. It cannot inspect every program on the cluster, take another group's machine or guess that two similar files mean the same thing.

---

# 6 · Where to spend the next hour

Imagine two offices with the same twelve orders. In one, six are copies. In the other, every order is different. A supervisor can remove half the arithmetic in the first office. In the second, the supervisor may add work without saving any. We have measured the first example. We do not know which office resembles the research group.

## First, measure the fresh work

1. **CPU:** repeat the Light result on new fields and machines. Check how much time goes into solving each neighborhood versus passing information between neighborhoods. Test Charm and Em1 separately.
2. **GPU:** compare Bismuth and QUDA on the same A100. Report how long each takes to get ready and how long each takes to finish a repeated order. A large preparation cost can change the winner.
3. **Whole project:** use one version of Bismuth for the final comparison. Results from different experiments can identify good ideas, but adding their gains together does not predict the final time.

## Then count the right repeats

For a real job, record when each stage starts and stops. Distinguish making the background, finding patterns, solving, summarizing, building tables and reading or writing files. Count time spent waiting separately. When two teams work at once, do not charge the same minute twice.

Count repeated questions with identical inputs and quality requirements. Check how expensive they are. Repeating a one-second lookup a hundred times matters less than repeating a one-hour solve once. Measure the cost of checking and loading a saved answer too.

> **Decision rule:** improve the solver unless a representative run shows enough expensive repeats to justify more coordination. Neither a count of orders nor a synthetic speedup proves a shorter research run.

The [technical manual](BISMUTH_TECHNICAL.md) defines the measurements. The [dated runbook](RUNBOOK-2026-12-17.md) keeps the original experiment details separate.
