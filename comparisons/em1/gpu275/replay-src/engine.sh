set -eu
echo '211b49d5ed6bcbb59f2eca612812b4732d2bd8a88ed5c53c969b685c5356f06f  bin/clean.inc' | sha256sum -c
mkdir -p bin/replay
python3 replay-src/overlay.py
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu -Ibin/replay -Iduet-src -Ireplay-src -DLEARNED device.cu bin/replay/roots.o -lcublas -o bin/replay/lib269_clean.so
