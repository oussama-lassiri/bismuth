#!/bin/bash
# usage: preview.sh REPORT_DIR OUT_DIR  (renders the PDF, then contact sheets for checking)
set -e
S=/home/oussama/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell
python3 "$1/build/render.py" "$1" "$S"
rm -rf "$2"; mkdir -p "$2"; pdfinfo "$1/Bismuth-Research-Report.pdf" | grep -E "Title|Pages"
pdftoppm -r 75 -png "$1/Bismuth-Research-Report.pdf" "$2/p"
python3 - "$2" <<'P'
from PIL import Image; import glob,sys
P=[Image.open(f) for f in sorted(glob.glob(sys.argv[1]+"/p-*.png"))]; w,h=P[0].size
for k in range(0,len(P),4):
    q=P[k:k+4]; m=Image.new("RGB",(4*w+30,h),"#888")
    for i,x in enumerate(q): m.paste(x,(i*(w+10),0))
    m.save(sys.argv[1]+f"/sheet{k//4}.png")
P
