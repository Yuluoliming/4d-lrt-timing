"""Windows timing queue with the archived host-idle criteria and stage boundaries."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/phase2_exploratory/plan_b/cpu_timing"
LOG = OUT / "host_load.tsv"
SCRIPT = Path(__file__).resolve()
sys.dont_write_bytecode = True
sys.path[:0] = [str(SCRIPT.parent), str(ROOT / "scripts/phase2")]

import host_load as H

H.OURS = (SCRIPT.name,)
CONTROLS = ("G100_gate", "G100_gate_pairs")


def record_path(threads, control, g, attempt):
    return OUT / f"t{threads}" / f"g{g:03d}_{control}_run{attempt}.json"


def worker(threads, control, first, last, attempt, idle_cpu_max):
    os.environ["OFFSET4D_THREADS"] = str(threads)
    p = psutil.Process()
    if threads == 1:
        p.cpu_affinity(list(range(16)))
    from production import COMBINED, OUT as EXP, P
    import numpy as np

    R = P.R
    P.check_freeze("test")
    geo = P.load_default(ROOT)
    mc = P.MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    sig = R.SignalSample(P.D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
    with np.load(P.D1 / "overlay_manifest.npz") as data:
        manifest = dict(data)
    ctl, cfg = R.control(control), dict(R.CHAIN)
    for g in range(first, last + 1):
        path = record_path(threads, control, g, attempt)
        if path.exists():
            continue
        w = P.overlay_window(g, sig, pu, manifest, 500)
        stages = {}

        def run(stage, func, *args):
            cpu0, t0 = p.cpu_times(), time.perf_counter()
            value = func(*args)
            t1, cpu1 = time.perf_counter(), p.cpu_times()
            stages[stage] = dict(wall=t1 - t0, user=cpu1.user - cpu0.user, sys=cpu1.system - cpu0.system)
            return value

        q = run("prep", R.prepare, w, ctl, g, geo)
        (a, m, c, ip, bits, _), _ = run("emit", R.emit_triplets, q, mc, P.NCH)
        aa, mm, cc = run("select", R.select_bit, q, a, m, c, bits, "full", "LRT")
        n_any = len(a)
        del a, m, c, ip, bits
        hits, start, msc, _, _ = run("chain", R.chain_candidates, q, aa, mm, cc, cfg)
        r = run("finish", R.chain_finish, q, hits, start, msc, cfg)
        base = (EXP if control == COMBINED else P.D2) / "production/test"
        with np.load(base / f"g{g:03d}/{control}.npz") as z:
            meta = json.loads(str(z["meta"]))
            ref = meta["runs"]["full-LRT"]
            assert np.array_equal(z["full-LRT/hits"], r["hits"]) and np.array_equal(z["full-LRT/nh"], r["nh"])
            assert (meta["n_triplets_any"], ref["n_triplets"], ref["n_candidates"], ref["n_kept"]) == (
                n_any, len(aa), r["n_candidates"], r["n_kept"])
        total = {k: sum(v[k] for s, v in stages.items() if s != "select") for k in ("wall", "user", "sys")}
        cpu = total["user"] + total["sys"]
        payload = dict(g=g, control=control, threads=threads, affinity=p.cpu_affinity(), stages=stages, total=total,
                       cpu_s=cpu, sys_share=total["sys"] / cpu, peak_gb=P.peak_gb(), same_as_reference=True,
                       n_triplets=len(aa), n_kept=int(r["n_kept"]), end=H.now(), attempt=attempt,
                       startup_idle_cpu_max_percent=idle_cpu_max)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)
        print(f"{H.now()} {control} t{threads} g{g} run {attempt}, CPU {cpu:.2f} s, system {payload['sys_share']:.2%}, "
              f"wall {total['wall']:.2f} s, peak {payload['peak_gb']:.2f} GiB", flush=True)
        del q, aa, mm, cc, hits, start, msc, r


def timed_job(threads, control, first, last, attempt):
    print(f"{H.now()} waiting for two samples below {H.CPU_IDLE_MAX:g}% without foreign Python before "
          f"{control} t{threads} g{first}–{last}, attempt {attempt}", flush=True)
    if H.wait():
        raise SystemExit("host idle wait timed out")
    label = f"{control}#t{threads}#g{first}-{last}#run{attempt}"
    stop = Path(str(LOG) + ".stop")
    stop.unlink(missing_ok=True)
    monitor = threading.Thread(target=H.monitor, args=(str(LOG), label))
    monitor.start()
    try:
        argv = [sys.executable, "-B", "-I", str(SCRIPT), "worker", str(threads), control,
                str(first), str(last), str(attempt), str(H.CPU_IDLE_MAX)]
        subprocess.run(argv, check=True, cwd=ROOT)
    finally:
        stop.touch()
        monitor.join()
    H.summary(str(LOG), label)


def queue():
    OUT.mkdir(parents=True, exist_ok=True)
    for threads in (1, 16):
        for control in CONTROLS:
            if any(not record_path(threads, control, g, 1).is_file() for g in range(400, 410)):
                timed_job(threads, control, 400, 409, 1)
            for g in range(400, 410):
                first = json.loads(record_path(threads, control, g, 1).read_text())
                if first["sys_share"] > .10 and not record_path(threads, control, g, 2).is_file():
                    timed_job(threads, control, g, g, 2)
    print(f"{H.now()} timing complete", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "queue":
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--idle-cpu-max", type=float, default=H.CPU_IDLE_MAX)
        arg = p.parse_args(sys.argv[2:])
        if not 0 < arg.idle_cpu_max <= 10:
            p.error("--idle-cpu-max must be in (0, 10]")
        H.CPU_IDLE_MAX = arg.idle_cpu_max
        queue()
    else:
        mode, threads, control, first, last, attempt, idle_cpu_max = sys.argv[1:]
        assert mode == "worker" and control in CONTROLS
        worker(int(threads), control, int(first), int(last), int(attempt), float(idle_cpu_max))
