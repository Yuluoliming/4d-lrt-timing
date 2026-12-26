"""Host-load guard for the Windows timing reruns (QA ruling 2026-12-21: re-time only while the host is fully idle).

wait            block until the host is idle: no python process other than ours (p23_produce.py, host_load.py) and
                the desktop app's blender-mcp helpers, and total CPU < 5 % of all logical CPUs in IDLE_SAMPLES
                consecutive 60 s samples; one line per sample.
monitor F LABEL every 15 s append to F: label, local time, total CPU %, CPU % of our p23_produce processes, foreign CPU %
                (total minus ours) and the foreign python processes; stops when F.stop exists.  Shares are of all
                logical CPUs.
summary F LABEL one line: samples, mean / max foreign CPU %, foreign python processes seen.
Usage: python -I scripts/phase2/host_load.py wait | monitor FILE LABEL | summary FILE LABEL
"""
import datetime as dt
import sys
import time
from pathlib import Path

import psutil

CPU_IDLE_MAX = 5.0
IDLE_SAMPLES = 2
WAIT_MAX_H = 72
OURS = ("p23_produce.py", "host_load.py")
EXEMPT = ("blender-mcp",)
NCPU = psutil.cpu_count()


def cmd(p):
    try:
        return " ".join(p.cmdline())
    except (psutil.Error, OSError):
        return ""


def classify():
    ours, foreign = [], []
    for p in psutil.process_iter(["name"]):
        nm = (p.info["name"] or "").lower()
        c = cmd(p)
        if any(s in c for s in OURS):
            ours.append(p)
        elif nm.startswith("python") and not any(s in c for s in EXEMPT):
            foreign.append(p)
    return ours, foreign


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def desc(ps):
    return ";".join(f"{p.pid}:{cmd(p)[-60:]}" for p in ps)


def wait():
    ok, t0 = 0, time.time()
    while time.time() - t0 < WAIT_MAX_H * 3600:
        _, f0 = classify()
        tot = psutil.cpu_percent(interval=60)
        _, f1 = classify()
        idle = tot < CPU_IDLE_MAX and not f0 and not f1
        ok = ok + 1 if idle else 0
        print(f"wait {now()} cpu {tot:5.1f}% foreign_python {len(f1)} {'idle' if idle else 'busy'} {ok}/{IDLE_SAMPLES} "
              f"{desc(f1)}", flush=True)
        if ok >= IDLE_SAMPLES:
            print(f"IDLE {now()}", flush=True)
            return 0
    print(f"TIMEOUT {now()}", flush=True)
    return 3


def monitor(fn, label):
    out, stop = Path(fn), Path(fn + ".stop")
    procs = {}
    psutil.cpu_percent(None)
    while not stop.exists():
        ours, foreign = classify()
        for p in ours:
            if p.pid not in procs:
                procs[p.pid] = p
                try:
                    p.cpu_percent(None)
                except psutil.Error:
                    pass
        time.sleep(15)
        tot = psutil.cpu_percent(None)
        mine = 0.0
        for pid, p in list(procs.items()):
            try:
                mine += p.cpu_percent(None) / NCPU
            except psutil.Error:
                del procs[pid]
        with out.open("a") as f:
            f.write(f"{label}\t{now()}\ttotal {tot:.1f}\tours {mine:.1f}\tforeign {max(tot - mine, 0.0):.1f}\t"
                    f"foreign_python {len(foreign)}\t{desc(foreign)}\n")
    return 0


def summary(fn, label):
    rows = [ln.split("\t") for ln in Path(fn).read_text().splitlines() if ln.startswith(label + "\t")]
    fr = [float(r[4].split()[1]) for r in rows]
    fp = sorted({r[6] for r in rows if r[6]})
    print(f"load {label}: samples {len(rows)} foreign_cpu_mean {sum(fr) / max(len(fr), 1):.2f}% max {max(fr, default=0):.2f}% "
          f"foreign_python {fp if fp else 'none'}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(wait() if a[0] == "wait" else monitor(a[1], a[2]) if a[0] == "monitor" else summary(a[1], a[2]))
