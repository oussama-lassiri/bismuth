#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
sha256sum --quiet -c blocks.sha256
ctx=$({ echo 'periodic gauge, antiperiodic time cSW=1.769 spin-major, column-major complex FP64 LE v1'; head -2 blocks.sha256; } | sha256sum)
rustc --edition 2021 --test "$src/reverse.rs" -o bin/test_reverse
bin/test_reverse
rustc --edition 2021 -O "$src/reverse.rs" -o bin/bench_openblas_conjugate
bin/bench_openblas_conjugate "${ctx%% *}"
