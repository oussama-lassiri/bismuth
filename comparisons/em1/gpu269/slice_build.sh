set -eu
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared projection.cu -lcublas -o bin/libprojection.so
python3 link_slice.py "$QUDA_BUILD"
