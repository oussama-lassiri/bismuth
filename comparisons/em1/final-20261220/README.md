# Final race of 20 December 2026: kits, records and development sources

What ran on PLEIADES for the final GPU race (GPU278), the final CPU race (CPU278) and the solver test after
them, with the records of the results. Copied on 20 December 2026 from the work folders outside the repository.
Read the [results](results-final-20261220/RESULTS.md) first; the
[research report](../../../research-report/Bismuth-Research-Report.pdf) puts them in context.

**Status.** Nothing here is built by cargo. Nothing here is merged into the library. None of it has passed
`scripts/gate.sh`, and there is no BENCHLOG row for it. The GPU engines are CUDA sources inside the kits. The CPU
solver is a patch that is not applied to `src/`.

## What is here

| Folder | Content | Files |
|---|---|---:|
| `results-final-20261220/` | Record of the GPU race, the QUDA-LapH run and the CPU race. `gpu/replay.txt` is the output of the kit's replay program on the returned logs. `final-chart.html` is a chart of the result. | 3 |
| `results-enginelab-20261220/` | Record of the solver test, job 23720926. `evidence/lab-23720926.log` is the job log as returned. | 3 |
| `results-combolab-20261220/` | Record of the combined-step test, job 23722526, added later on 20 December. `evidence/lab-23722526.log` is the job log as returned. `check/recompute.py` recomputed the job's figures from its 18 run logs, which are not here; `check/recomputed.json` is its output, with all 12 timings of every run. `combolab-chart.html` is a chart of the result. | 5 |
| `gpu278/` | Source folder of the GPU race kit: harness, Duet2 engine (`engine/`), Duet engine (`duet-src/`), QUDA arm (`base/`), LapH eigenvector program (`laph/`), job scripts and the packager. | 57 |
| `gpu278-qlaph/` | The QUDA-LapH rival kit without its third-party source archives, and its packager. | 19 |
| `gpu278-dev/` | Working notes and tools behind Duet2 (`engine/`), checks of an outside proposal (`verify/`), and the scripts that produced fields, bases and the final package. | 26 |
| `fields/` | How the Em1-like gauge fields were generated (`em1field/FIELD.md`) and the notes of the LapH eigenvector program. | 19 |
| `cpu278/` | CPU race kit: job scripts (`cluster/`), harness (`kit/`), packager, the local results of 19 December and the CPU solver as a patch (`release/cpu278.patch`). | 21 |
| `beyond-duet2/` | Research after the race: `FINDINGS.md`, the programs behind it, the Duet3 engine and two A100 kits. `a100-kit/enginelab` ran as job 23720926 and `a100-kit/combolab` as job 23722526. | 87 |

## How each kit was compared with what ran

Checked on 20 December 2026. "Sealed kit" is the archive that was uploaded to the cluster.

| Kit | Sealed archive, SHA-256 | Result |
|---|---|---|
| GPU278 | `d8a044ad3159dd04d465dbec034c8682bfd0eaf37edf9af5d96f42986f5beb02` | `gpu278/package.sh`, run on this folder, produced the sealed archive byte for byte. See the note below on what that needs. |
| CPU278 | `f917e57a3781a1081d6f47aa66cd46f0d3c5af0e150ec2002adff3bd59dd65c6` | The 15 files of `kit/` and `cluster/` that were shipped are identical to the sealed kit. `kit/modes.py` was not shipped. The kit's `src/` is covered by the patch, see below. |
| QUDA-LapH | `7e0331c1dcbfdb7debc00bca0908fae2962c8fe2cff161428cabdd4e1b5bd06e` | Of the 23 entries of its `SHA256SUMS`, 16 verify here, 1 was altered (next section) and 6 are third-party archives that are not here. |
| enginelab | `a18f9e5350d72f0651f7a80f3dd57046fe1a1f343512c1d39d75ac5f1e8dff87` | Identical to the sealed kit; all 33 entries of its `SHA256SUMS` verify. |
| combolab | `54c9a38336cb141f840fb296158c2c7e41c2e5982281d8c308e3c7b187ddaa1b` | Identical to the sealed kit; all 29 entries of its `SHA256SUMS` verify. |

**The GPU kit and the commit it names.** The kit carries 71 solver files that are not copied here: they are
`src/` and `gpu/` of the repository. `package.sh` takes them with `git archive` from commit
`a6025adcb013e7e336016ea53e12cea1e58495c5`. That commit was rewritten before publication and is
`fc75843e4ff23a103b60d803e5c0be0d5a02b083` in the public history (see the newest entries of `HANDOFF.md`). The two
have the same `src` and `gpu` trees (`777badda8b44`, `1ce11b2e737d`).

- With the old commit object, which exists only on the workstation, `package.sh` reproduces the sealed archive
  exactly.
- From a clone of the public repository `package.sh` stops, because the old commit is not there.
- With `rev` set to the new hash it builds from a clone. Of the 128 files of that kit, 126 are identical to the
  sealed kit. `REVISION` and its line in `SHA256SUMS` differ, because they record the commit id and the checksum
  of the git archive, which contains the commit id.

The `rev` line is left as it ran.

**The CPU solver patch.** `cpu278/release/cpu278.patch` (SHA-256 `82ad4c99…6429635`) is the difference between
the repository's `src/` and the source that ran as CPU278. Applied to an export of `fc75843`, it gives a `src/`
identical to the one in the sealed CPU kit (70 files). `cpu278/package.sh` expects that patched `src/` beside
it and the old commit id, so it records how the kit was built and does not run from a clone.

Tests, all run on 20 December 2026 with `OPENBLAS_NUM_THREADS=1`. "Unit tests" is `cargo test --lib` of the root
package.

| Source tree | `cargo test --release`, all tests | Unit tests, release | Unit tests, debug |
|---|---|---|---|
| `fc75843`, as pushed | not run | 98 passed | 86 passed, **12 failed** |
| `fc75843` with the patch: the source measured as CPU278 | 150 passed | 106 passed | 106 passed |
| This branch's `src/`, without the patch | 156 passed | 112 passed | 96 passed, **16 failed** |
| This branch's `src/` with the patch: never timed, not committed | 164 passed | 120 passed | 120 passed |

The debug failures have one cause: an index calculation at `src/dirac/mrhs.rs:210` subtracts below zero. A debug
build stops there (14 of the 16; the other two are campaign tests that fail along with them). A release build
wraps to the intended index, and all tests pass. With the patch every test passes in both builds.
The patch also applied cleanly to this branch's `src/` on that day. It is kept as a file because that combination has
not been measured on the cluster, and because merging it is the owner's decision under `AGENTS.md`.

Since the branches were united on 21 December the patch no longer applies to `src/`: its changes to `gauge.rs` and
`mrhs.rs` are rejected. The library has meanwhile lost the overflow itself, and its debug tests pass.

## Files that differ from what ran

| File | Change | Reason |
|---|---|---|
| `gpu278/windows.txt.in` | The cluster login reads `<user>@<pleiades-login-node>`. | Private. The file is the launcher template and is not part of the sealed kit. |
| `gpu278-qlaph/QLAPH.md` | On one line the workstation's host name reads `<workstation>`. | Private. Its line in `SHA256SUMS` no longer verifies. `SHA256SUMS` itself is unchanged. |
| `results-final-20261220/RESULTS.md` | Since 23 December the raced GPU solver is called Duet2 where the text said Duet. | Duet is the solver of 18 December. No number changed. |

Every other file is a byte-for-byte copy of its source. `cpu278/windows.txt.in` already used a placeholder.

## Not in the repository

| What | Why |
|---|---|
| Gauge fields, eigenvector bases and result tables: `gpu278-fields.tar` (1.1 GB, SHA-256 `d3d91ff2…d89e5969`), `cpu278-field.tar` (0.4 GB, `4714e47a…ab0a480`), bases (42 GB) | Size. `fields/em1field/FIELD.md` says how the Em1-like fields were made. |
| Evidence archives as returned by the cluster, and their unpacked logs: `gpu278-evidence.tar.gz` (`5012fd4e83910877c8815e9716bac099eb077f8502e6654220c72596a43fdc38`), `cpu278-evidence.tar.gz` (`a4264abd25ee78a50b190c8f66e78b2e5e44520a5bec57b56157733f763c3fc9`), `enginelab-evidence.tar.gz` (`1fb967bf19f06fa24d083f50dc1f0089acc57b11d67085519cc733dea9e1fd89`), `combolab-evidence.tar.gz` (`2cdd80be41a4988c9a5c3269e950d439140aac113a4c8d34939c32d6f48c8c4b`) | The logs carry a cluster user name in file paths. An edited copy would no longer match these checksums, which the records cite. The owner keeps the originals. |
| Third-party sources: QUDA `c1224c5`, quda_laph `e74c74b`, CCCL `263dd82`, OpenBLAS 0.3.28, Eigen, CPM 0.40.2 (the `src/` folder of the QUDA-LapH kit) and openQCD 2.4.3 | Not ours. Each is public; the QUDA-LapH kit's `SHA256SUMS` lists the exact archives. |
| The sealed kit archives and the Windows launchers | The archives can be compared through the checksums above. The launchers carry a login. |
| Builds, binaries and local logs | Regenerable, or tied to the workstation. |
| The parallel thread's work folder (`duet-frontier/`) | Not this thread's work. Exception: Comet's source files in `beyond-duet2/a100-kit/*/comet/` are byte-for-byte copies from that folder. They are here because the two A100 kits shipped them. |
| Reading notes on papers, public configurations and quda_laph | Working notes that were not reviewed for publication. |

## References that point outside this folder

The records are copied unchanged, so some paths in them name the work folders. These are not here:
`in/*.tar.gz`, `gpu/` and `cpu/` (except `gpu/replay.txt`), `evidence/out-*`, `logs/n-*.out`, `a100-kit/*.tar.gz`,
`a100-kit/*-windows.txt`, `../pleiades-paste/`, `../duet-frontier/`, and `../kit/` in `gpu278-dev/engine/README.md`.

Development scripts in `gpu278-dev/`, `fields/` and `beyond-duet2/` contain absolute paths of the workstation.
They record what ran. They do not run from a clone.

## Third-party notice

`gpu278-qlaph/patches/0001-cxx20.patch` and `gpu278-qlaph/patches-optional/0101-half-sloppy-NOT-UPSTREAM.patch`
apply to quda_laph, revision `e74c74b`
([github.com/cosmon-collaboration/quda_laph](https://github.com/cosmon-collaboration/quda_laph), BSD 3-Clause
License, Copyright (c) 2024, cosmon-collaboration). The unchanged context lines in them are from that project.
The second patch is ours and is not part of upstream.
