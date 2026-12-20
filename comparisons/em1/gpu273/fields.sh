#!/bin/bash
set -euo pipefail
sed '/for (n, seed) in/c\    for (n, seed) in [(24, 0x52660b), (24, 0x52660c)] {' base/fields.rs > heldout.rs
grep -Fxq '    for (n, seed) in [(24, 0x52660b), (24, 0x52660c)] {' heldout.rs
rustc -O --edition 2021 --extern bismuth=bin/libbismuth.rlib heldout.rs -o bin/heldout
test ! -e 0x52660b && test ! -e 0x52660c || exit 1
bin/heldout
sha256sum 0x52660b 0x52660c >heldout.sha256
