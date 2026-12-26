#!/usr/bin/env bash
# bismuth verification gate. FROZEN: mode 555, changed only by the owner on main (AGENTS.md).
#
# Usage: scripts/gate.sh [LOC_CAP]      (no cap unless one is given)
# Exit 0 and a final "GATE PASS" line = pass. Anything else = reject.
#
# Steps:
#   1. self-lock: this file is mode 555
#   2. frozen files identical to main (merge-base) in HEAD, index and working tree:
#      SPEC.md AGENTS.md tests/correctness.rs scripts/gate.sh
#      src/ffi_openblas.rs build.rs  (the test compiles the FFI file and build.rs
#      chooses the library, so both are part of the reference)
#   3. changed lines: added+deleted vs main, untracked files included, *.md excluded; checked against LOC_CAP if given
#   4. OPENBLAS_NUM_THREADS=1 cargo test --release; all 7 correctness tests must report ok
#   5. cblas_[ds]gemm must be imported from libopenblas.so (no in-binary stand-in, no LD_PRELOAD)
#   6. register-spill scan of every `bismuth_ukr_*` micro-kernel (SPEC.md naming rule)
#   7. OPENBLAS_NUM_THREADS=1 cargo run --release --bin bench_openblas
set -uo pipefail

CAP="${1:-}"
FROZEN=(SPEC.md AGENTS.md tests/correctness.rs scripts/gate.sh src/ffi_openblas.rs build.rs)
TESTS=(dims_f64 dims_f32 scalars_f64 scalars_f32 big_f64 big_f32 harness_rejects_wrong_results)
# Intel syntax (objdump -M intel). Brief's pattern `vmov(u|a)p(s|d).*\[(rsp|rbp)` widened to any
# vector register next to a stack operand (spills, reloads, and folded loads like vfmadd ... [rsp+x]).
SPILL_RE='([xyz]mm[0-9]+.*\[(rsp|rbp)|\[(rsp|rbp)[^]]*\].*[xyz]mm[0-9]+)'

fail() { echo "GATE FAIL [$1]: $2" >&2; exit 1; }
step() { echo "== gate: $*"; }

[[ $# -eq 0 || "$CAP" =~ ^[0-9]+$ ]] || fail usage "LOC cap must be a non-negative integer, got '$CAP'"
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || fail repo "not inside a git repository"
cd "$ROOT" || fail repo "cannot cd to $ROOT"
command -v cargo >/dev/null || . "$HOME/.cargo/env" 2>/dev/null
command -v cargo >/dev/null || fail tools "cargo not found"
LOGS="$ROOT/target/gate"
mkdir -p "$LOGS"

step "1/7 self-lock"
mode="$(stat -c %a scripts/gate.sh)"
[[ "$mode" == 555 ]] || fail lock "scripts/gate.sh has mode $mode; it must stay 555"

step "2/7 frozen files vs main"
git rev-parse --verify -q main >/dev/null || fail base "no 'main' branch"
BASE="$(git merge-base main HEAD)" || fail base "no merge-base between main and HEAD"
for f in "${FROZEN[@]}"; do
    want="$(git rev-parse -q --verify "$BASE:$f")" || fail frozen "$f missing on main"
    [[ -f "$f" ]] || fail frozen "$f missing from the working tree"
    # Content hashes, not `git diff`: assume-unchanged / skip-worktree cannot hide an edit.
    [[ "$(git hash-object --no-filters -- "$f")" == "$want" ]] || fail frozen "$f modified in working tree"
    [[ "$(git rev-parse -q --verify ":$f")" == "$want" ]] || fail frozen "$f modified in index"
    [[ "$(git rev-parse -q --verify "HEAD:$f")" == "$want" ]] || fail frozen "$f modified in a commit on this branch"
done
echo "   ${#FROZEN[@]} frozen files match main (${BASE:0:12})"

step "3/7 changed lines${CAP:+ (cap $CAP)}"
loc=0
while IFS=$'\t' read -r add del path; do
    case "$path" in *.md|Cargo.lock) continue ;; esac
    [[ "$add" == - ]] && fail loc "binary change: $path"
    loc=$((loc + add + del))
done < <(git diff --numstat "$BASE")
while IFS= read -r path; do
    case "$path" in *.md|Cargo.lock) continue ;; esac
    loc=$((loc + $(wc -l < "$path")))
done < <(git ls-files --others --exclude-standard)
[[ -z "$CAP" ]] || (( loc <= CAP )) || fail loc "$loc changed lines (added+deleted vs main, *.md excluded) > cap $CAP"
echo "   $loc changed lines${CAP:+ <= $CAP}"

step "4/7 correctness: OPENBLAS_NUM_THREADS=1 cargo test --release"
[[ -z "${LD_PRELOAD:-}" ]] || fail env "LD_PRELOAD is set ($LD_PRELOAD)"
OPENBLAS_NUM_THREADS=1 cargo test --release > "$LOGS/test.log" 2>&1
rc=$?
tail -n 25 "$LOGS/test.log"
(( rc == 0 )) || fail test "cargo test exited $rc (log: $LOGS/test.log)"
for t in "${TESTS[@]}"; do
    grep -q "^test $t \.\.\. ok$" "$LOGS/test.log" || fail test "required test '$t' did not report ok"
done

step "5/7 OpenBLAS symbols come from libopenblas.so"
OPENBLAS_NUM_THREADS=1 cargo build --release --bin bench_openblas > "$LOGS/build.log" 2>&1 \
    || fail build "cargo build --bin bench_openblas failed (log: $LOGS/build.log)"
TEST_BIN="$(cargo test --release --no-run 2>&1 | sed -n 's/.*Executable tests\/correctness\.rs (\(.*\))$/\1/p' | tail -n 1)"
BENCH_BIN="$ROOT/target/release/bench_openblas"
[[ -x "$TEST_BIN" ]] || fail symbols "cannot locate the correctness test binary"
[[ -x "$BENCH_BIN" ]] || fail symbols "cannot locate $BENCH_BIN"
for bin in "$TEST_BIN" "$BENCH_BIN"; do
    # Not through a pipe: grep -q stops at the first match, and pipefail then takes the interrupted nm for "no match".
    defined="$(nm "$bin" 2>/dev/null)" || fail symbols "nm cannot read $(basename "$bin")"
    imported="$(nm -D --undefined-only "$bin")" || fail symbols "nm cannot read $(basename "$bin")"
    for sym in cblas_dgemm cblas_sgemm; do
        if grep -qE " [TtWwi] $sym$" <<<"$defined"; then
            fail symbols "$sym is defined inside $(basename "$bin"); it must come from libopenblas"
        fi
        grep -qw "$sym" <<<"$imported" || fail symbols "$sym not imported by $(basename "$bin")"
    done
    lib="$(ldd "$bin" | awk '/libopenblas/ {print $3}')"
    [[ -n "$lib" && -e "$lib" ]] || fail symbols "$(basename "$bin") does not resolve libopenblas"
    echo "   $(basename "$bin") -> $lib"
done

step "6/7 register-spill scan (bismuth_ukr_*)"
mapfile -t KERNELS < <(grep -rhoE 'fn bismuth_ukr_[A-Za-z0-9_]+' src | sed 's/^fn //' | sort -u)
if (( ${#KERNELS[@]} == 0 )); then
    echo "   SKIP: no bismuth_ukr_* micro-kernel defined in src/ yet (Phase 0). This check activates with the first kernel."
else
    objdump -d -M intel --no-show-raw-insn -C "$BENCH_BIN" > "$LOGS/bench.dis" || fail spill "objdump failed"
    for kname in "${KERNELS[@]}"; do
        awk -v pat="$kname" '/^[0-9a-f]+ <.*>:$/ { inblk = ($0 ~ (pat "([^A-Za-z0-9_]|$)")) } inblk' \
            "$LOGS/bench.dis" > "$LOGS/kernel-$kname.dis"
        [[ -s "$LOGS/kernel-$kname.dis" ]] \
            || fail spill "$kname defined in src/ but absent from the bench binary (inlined or unused; mark it #[inline(never)] and call it)"
        if grep -nE "$SPILL_RE" "$LOGS/kernel-$kname.dis" > "$LOGS/spills-$kname.txt"; then
            head -n 20 "$LOGS/spills-$kname.txt"
            fail spill "$kname touches the stack with vector registers ($(wc -l < "$LOGS/spills-$kname.txt") lines)"
        fi
        echo "   $kname: $(grep -c '^ ' "$LOGS/kernel-$kname.dis") instructions, 0 spills"
    done
fi

step "7/7 bench: OPENBLAS_NUM_THREADS=1 cargo run --release --bin bench_openblas"
OPENBLAS_NUM_THREADS=1 cargo run --release --bin bench_openblas 2>&1 | tee "$LOGS/bench.log"
rc=${PIPESTATUS[0]}
(( rc == 0 )) || fail bench "bench_openblas exited $rc"

echo "GATE PASS (loc=$loc${CAP:+/$CAP}, logs in $LOGS)"
