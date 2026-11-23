#!/usr/bin/env python3
"""Run a child command and report wall time and peak RSS (KiB)."""
import resource
import subprocess
import sys
import time

if __name__ == "__main__":
    start = time.monotonic()
    rc = subprocess.run(sys.argv[1:]).returncode
    elapsed = time.monotonic() - start
    rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"MEASURE seconds={elapsed:.2f} max_rss_kib={rss_kib} exit={rc}", flush=True)
    sys.exit(rc)
