#!/bin/bash
# regs.sh "<include flags>" SOURCE PATTERN : registers per kernel for the A100 target
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Xptxas -v $1 -Ibismuth/gpu -I. $2 -lcublas -o /dev/null 2>&1 | python3 -c "
import sys,re
k=None
for l in sys.stdin:
    if m:=re.search(r\"entry function '(\S+?)'\",l): k=m[1]
    if (m:=re.search(r'Used (\d+) registers.*',l)) and re.search(r'$3',k): print(k[:24],m[0][:120])"
