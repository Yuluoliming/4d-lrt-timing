"""POST-FREEZE EXPLORATORY (list B2): memory log of the timing runs, one line every 15 s while a b2_cpu_seconds.py process exists:
local time, physical memory available, commit available, working set and private bytes of our process (GB).  Private bytes
well above the working set mean that part of our process has been paged out.  Stops when FILE.stop exists.
The last argument only marks the process as ours for the load guard.
Usage: python -I scripts/phase2_exploratory/b2_mem_log.py FILE b2_host_load.py
"""
import ctypes as C
import sys
import time
from pathlib import Path

import psutil


class M(C.Structure):
    _fields_ = [("n", C.c_ulong), ("load", C.c_ulong)] + [(k, C.c_ulonglong) for k in ("tot", "avail", "tpage", "apage", "tv", "av", "aev")]


def find():
    """The largest b2_cpu_seconds.py process and its label (the venv launcher has the same command line)."""
    best = None
    for p in psutil.process_iter(["name"]):
        if not (p.info["name"] or "").lower().startswith("python"):
            continue
        try:
            c = p.cmdline()
            if any("b2_cpu_seconds.py" in s for s in c):
                k = next(i for i, s in enumerate(c) if "b2_cpu_seconds.py" in s)
                r = p.memory_info().rss
                if best is None or r > best[0]:
                    best = (r, p, "#t".join(c[k + 1:k + 3]))
        except psutil.Error:
            pass
    return best


def main():
    out, stop, G = Path(sys.argv[1]), Path(sys.argv[1] + ".stop"), 2**30
    while not stop.exists():
        b = find()
        if b:
            try:
                m = M(); m.n = C.sizeof(M); C.windll.kernel32.GlobalMemoryStatusEx(C.byref(m)); i = b[1].memory_info()
                with out.open("a") as f:
                    f.write(f"{b[2]}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\tavail {m.avail / G:.1f}\tcommit {m.apage / G:.1f}\tws {i.rss / G:.1f}\tprivate {i.private / G:.1f}\n")
            except psutil.Error:
                pass
        time.sleep(15)


if __name__ == "__main__":
    main()
