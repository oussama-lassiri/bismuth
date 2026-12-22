# AGENTS.md: bismuth multi-agent governance (FROZEN)

Frozen at Phase 0 (2026-12-11). Only the owner changes this file, on `main`. `scripts/gate.sh`
rejects any branch that touches it. On 2026-12-22 the owner removed the fixed cap of 120 changed lines
per ticket and the standing coordinator; older records still mention both.

## 1. Roles

| Role | Who and what | May write | Never |
|---|---|---|---|
| **Owner** | Approves each phase and every change to a frozen file. | anything, on `main` | - |
| **Coordinator** | The agent the owner gives a piece of work to, for that work only. Does it directly or writes tickets, runs the gate, keeps `BENCHLOG.md` and `HANDOFF.md`. | the files the work needs, on `astra-interim` or a branch for it; merges only by section 3 | change a frozen file without the owner's approval; merge on prose |
| **Builder** | An agent that gets a ticket from the coordinator. One ticket = one file, one locked signature. | the single file the ticket names | touch a second file; change a signature; add a trait, crate or dependency |
| **Auditor**: GPT (Sol) | **Read-only and hostile.** Hunts register spills, UB, unsound `unsafe`, bloat and benchmark cheats. | audit reports only | write code, except as fallback builder after another agent hits the 2-Strike Kill Switch on a hypothesis |

## 2. Frozen files

Changed only by the owner on `main`; `scripts/gate.sh` compares each against `main` in HEAD, index and
working tree:

`SPEC.md` · `AGENTS.md` · `tests/correctness.rs` · `scripts/gate.sh` (mode 555) · `src/ffi_openblas.rs` ·
`build.rs`

`src/ffi_openblas.rs` and `build.rs` are frozen because the correctness test compiles the FFI file and
`build.rs` chooses which library counts as OpenBLAS. Editing either could turn the reference into
bismuth itself.

## 3. Merge rule: never on prose

A ticket, or library code the owner assigned directly, merges into `astra-interim` only with all of:
1. `scripts/gate.sh [cap]` exit 0, ending in `GATE PASS` (correctness, frozen files, changed lines, symbol
   provenance, spill scan, bench);
2. a new `BENCHLOG.md` row with the gate's measured numbers (commit, date, load average, the table rows
   the change targets);
3. the Complexity Tax satisfied (section 4).

"Should be faster", "looks correct" and "the auditor agreed" are not evidence. Only the gate and the
bench count.

## 4. Complexity Tax

A change with **more than 50 net LOC** (added minus deleted, code files only) must show **at least
+3.0% measured GFLOP/s** on the rows it targets, against the previous BENCHLOG row on the same host
and suite. Otherwise it is reverted without discussion: undo the attempt's own changes, nobody else's,
and delete the new files it created.

A new operation has no earlier row to compare with. It needs passing conformance tests and the owner's
approval instead. Existing routines get no such exemption.

There is no fixed cap on changed lines (added + deleted): the gate reports them, and enforces a cap only
when it is given one.

## 5. 2-Strike Kill Switch

Two failed attempts on one hypothesis (gate FAIL, or a gate PASS that misses the hypothesis's
promised gain) end it:
1. kill the branch or revert the working tree;
2. log the hypothesis, both attempts and their numbers in `BENCHLOG.md` under "Killed hypotheses";
3. pivot to a different hypothesis. If another agent was the builder, GPT may take one fallback attempt on a
   *new* hypothesis, not a third try at the same one.

## 6. Ticket template (coordinator -> builder)

```text
Ticket <id>: <hypothesis in one line, with the expected gain and the BENCHLOG row it moves>
File: <exactly one path>          Signature (locked): <fn signature>
Budget: no new traits, no new crates, no other file
Done when: scripts/gate.sh passes; report the gate tail and the target rows
```

## 7. Engineering rules every agent follows

- Architecture and micro-kernel rules are in `SPEC.md` section 6. Micro-kernels are named
  `bismuth_ukr_*` and are `#[inline(never)]`, so the gate's spill scan can find them.
- `src/reference.rs` is never deleted or made faster. It is the baseline and the semantic spec.
- No runtime dependencies. `std`/`core` only.
- Every `unsafe` block carries a `// SAFETY:` comment naming the invariant.
- The host is a live server. Benchmark only through `bench_openblas` and `bench_dominance`; any other
  benchmark, including `bench_dirac` (it can use the GPU), needs the owner's approval. Never run anything
  that pins all cores for long, and never touch other projects' processes or containers.
