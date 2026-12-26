"""Host-load guard for B2: scripts/phase2/host_load.py (unchanged, registered) with the B2 / B3 scripts counted as ours.
Same rules: idle = no other python process and total CPU < 5 % in two consecutive 60 s samples; one load line every 15 s.
mem: block until 38 GB of physical memory and 58 GB of commit are free; one line a minute.  S0 and S2_50 peak at 49 GB of
working set; Windows then trims idle desktop programs, as during the production.  The commit limit keeps them from starting
next to another large program (with the game of 2026-12-21 open, 50 GB were free).
Usage: python -I scripts/phase2_exploratory/b2_host_load.py wait | mem | monitor FILE LABEL | summary FILE LABEL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
import host_load as H  # noqa: E402

H.OURS = ("b2_cpu_seconds.py", "b2_host_load.py", "b3_pre_amb_eff.py", "win_idle_queue.sh")


def mem():
    import ctypes as C
    import time

    class M(C.Structure):
        _fields_ = [("n", C.c_ulong), ("load", C.c_ulong)] + [(k, C.c_ulonglong) for k in ("tot", "avail", "tpage", "apage", "tv", "av", "aev")]
    while True:
        m = M(); m.n = C.sizeof(M); C.windll.kernel32.GlobalMemoryStatusEx(C.byref(m)); a, c = m.avail / 2**30, m.apage / 2**30
        ok = a >= 38 and c >= 58
        print(f"mem {H.now()} physical {a:.1f} GB, commit {c:.1f} GB free {'ok' if ok else 'wait'}", flush=True)
        if ok:
            return 0
        time.sleep(60)


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(mem() if a[0] == "mem" else H.wait() if a[0] == "wait" else H.monitor(a[1], a[2]) if a[0] == "monitor" else H.summary(a[1], a[2]))
