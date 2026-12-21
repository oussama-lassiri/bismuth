#!/usr/bin/env python3
"""Prefix every stdin line with seconds since start (monotonic clock), flush per line."""
import sys, time
t0 = time.monotonic()
for line in sys.stdin:
    sys.stdout.write(f'[{time.monotonic() - t0:11.3f}] {line}')
    sys.stdout.flush()
