"""A subprocess is required because the explicit CBLAS diagnostic calls exit."""
import os
import subprocess
import sys

CODE = r"""
import ctypes as c
import sys
lib = c.CDLL(sys.argv[1])
fn = lib.cblas_xerbla
fn.argtypes = [c.c_int, c.c_char_p, c.c_char_p]
fn.restype = None
fn(int(sys.argv[2]), b'BismuthProbe', b'%s %.2f %d\n',
   b'x' * int(sys.argv[3]), c.c_double(1.25), c.c_int(-13))
"""

if __name__ == "__main__":
    for p, count in ((7, 3), (0, 2048)):
        result = subprocess.run([sys.executable, "-B", "-c", CODE, sys.argv[1], str(p), str(count)], capture_output=True)
        assert result.returncode == (0xFFFFFFFF if os.name == "nt" else 255), result.stderr
        prefix = b"Parameter 7 to routine BismuthProbe was incorrect\n" if p else b""
        assert result.stderr == prefix + b"x" * count + b" 1.25 -13\n", result.stderr
    print("Explicit CBLAS diagnostic formats its arguments and exits")
