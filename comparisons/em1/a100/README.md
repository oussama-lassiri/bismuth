# GPU266: two-field A100 solve screen

**Not a result.** This kit tests a complete 16-input solve on generated
fields. It does not time the 800-input projection workflow, estimate a
production speedup, or change Bismuth's production solver.

## Running on PLEIADES

Use a fresh private extraction on the login node. Leave the existing
$HOME/bi-rivals.iGFcScNE/{quda,quda-build} intact. Requires the pinned
sm_80 build from the earlier paired run, including invert_test build
metadata, the 2025 module stack, and libcrypto.so.3 for SHA-256.

    sha256sum --quiet -c SHA256SUMS
    bash submit.sh
    bash status.sh

Submission is once per extraction. The CPU job compiles the clean and
instrumented drivers, links the existing QUDA libraries, and writes the
three fields. No CUDA execution on the CPU allocation. The diagnostic
GPU job starts with small cross-checks, including all 9 Charm and 3 Light
QUDA configurations. Only a successful rehearsal unlocks the ranking.
The rank job waits for diagnostics to end but does not require the later
diagnostic measurements to succeed. Neither job resubmits itself. Each
has one hour and stops launching visits with five minutes remaining.
If a job fails, keep the folder: read its last START line and the matching
visit log. A failed, incomplete or newly tuning ranked visit is not a win.

The build manifest covers the fields, private programs, generated CUDA
source, and QUDA libraries and build metadata. Runtime checks confirm
the actual engine and GCC runtime by path. GPU logs, UUID, module list,
placement mask, linked library lists and hashes are kept next to each run.
The two GPU jobs can receive different devices. Never pool their times.

## Reading the evidence

Each phase has a separate folder. Its visits.jsonl contains completed
visits in the exact order of A100-schedule.csv, with the original row,
field digest, warmup (pass -1), measurement (0), and any extra diagnostics
(1 and 2). Each visit has a raw log, including QUDA parameters, counters
and failures. Log times ending in _ms are milliseconds per batch unless
stated otherwise. Recompute the summaries after both jobs exit:

    python3 -B analyze.py rank/visits.jsonl rank
    python3 -B analyze.py diagnostic/visits.jsonl diagnostic
    bash collect.sh

collect.sh waits for no jobs: it exits without replacing evidence.tar.gz if
any job is still active or its state is unknown. Use bash collect.sh --partial
only for an intentional snapshot. The archive excludes fields, libraries and solutions.
Only use COMPLETE results with a successful job exit and intact manifests.
The archive contains run logs with cluster paths and host identifiers.

- **Rank:** compare delivery_ms (canonical input to canonical output) first;
  api_ms is the native call with host buffers ready. Both include required
  transfers, synchronization and internal checks. Verify_ms is an independent
  full CPU check of each lane outside both clocks. Time per input divides
  by 16. No CPU-side packing charged to QUDA. For each fixed rival the
  analysis takes the median of paired ratios, never the ratio of medians.
- **First use:** first.csv labels the very first QUDA visit (R0c0, position
  2) as cold_cache=1, and first_arm=1 for every new solver/width/mass.
  Other visits can also tune. first_elapsed_ms is from driver entry through
  the first warm delivery, including file I/O, CPU reference setup, buffer
  allocation, operator check where applicable, generation and hashing.
  It is not a bare solver startup cost. process_s includes startup, checks
  and teardown. setup_ms includes native_alloc_ms or mg_setup_ms; don't add.
- **Diagnostics:** events in order: upload, RHS formation/scaling, Schur
  solve, odd reconstruction, full residual, download, host upload calls,
  host download calls. First six are same-stream event intervals; last two
  are host times that can overlap them. Intervals can include idle time.
  uncovered_ms is API minus the first six, not a pure PCIe cost. COPY is
  a separate exact-size round trip. switches counts Poly8 to FP32 changes
  only in this build. repeat_delta is per-lane relative L2 distance from
  pass 0. TEST_GPU_TRANSPOSE is a follow-up flag if median combined
  conversion exceeds 5 ms/input for pinned parallel; no change to ranking.
- **Scope:** checksums, finite values and independent full residuals are
  necessary conditions, not evidence that these fields represent real
  ensembles. The rehearsal is not scored. See STEP1.md for the protocol.

## Local review

Run python3 -B test_screen.py for the rejection tests. From a repository
checkout, bash package.sh /absolute/existing/output/directory exports the
fixed revision and this harness. Formatting patches are not part of it.
