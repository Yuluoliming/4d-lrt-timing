"""POST-FREEZE EXPLORATORY (list B2): process CPU-seconds (user + sys) of the frozen chain, one control per process, on the
timing windows g = 400-409 (full-LRT run, stage definitions of scripts/phase2/p24_timing.py).

THREADS = 1   NUMBA_NUM_THREADS = 1 and the process bound to the P cores (logical CPUs 0-15 of the i9-13980HX): the CPU-seconds
              of a single-threaded run; wall time is recorded next to it and should agree (no waiting)
THREADS = 16  the configuration of the published wall-time table (no binding): the CPU-seconds that such a run consumes
Per stage: wall and process CPU time around prepare, emit_triplets, chain_candidates and chain_finish (ambiguity resolution
+ fit + truth matching; the truth matching is < 0.1 s).  select_bit (a mask copy) is timed but not part of the total, as in
the published table.  The kernels come from the on-disk cache.  Every run is checked against the production file: identical
hit arrays, triplet, candidate and kept counts.
Output: outputs/phase2_exploratory/b2_cpu_seconds/t<THREADS>/gNNN_<control>.json
Usage: python -I scripts/phase2_exploratory/b2_cpu_seconds.py CONTROL THREADS [FIRST LAST]
"""
import json
import os
import sys
import time
from pathlib import Path

CONTROL, NT = sys.argv[1], int(sys.argv[2])
FIRST, LAST = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (400, 409)
os.environ["OFFSET4D_THREADS"] = str(NT)
os.environ["NUMBA_NUM_THREADS"] = str(NT)
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import psutil  # noqa: E402

PROC = psutil.Process()
if NT == 1:
    PROC.cpu_affinity(list(range(16)))
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/phase2")]
import numpy as np  # noqa: E402

import p23_produce as P  # noqa: E402

R = P.R
OUT = ROOT / f"outputs/phase2_exploratory/b2_cpu_seconds/t{NT}"


def cpu():
    t = PROC.cpu_times()
    return t.user, t.system


class Stage:
    def __init__(self):
        self.d = {}

    def run(self, name, f, *a):
        c0, t0 = cpu(), time.perf_counter()
        out = f(*a)
        t1, c1 = time.perf_counter(), cpu()
        self.d[name] = {"wall": t1 - t0, "user": c1[0] - c0[0], "sys": c1[1] - c0[1]}
        return out


def main():
    assert 400 <= FIRST <= LAST <= 409
    P.check_freeze("test")
    geo = P.load_default(ROOT); mc = P.MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    sig = R.SignalSample(P.D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
    man = dict(np.load(P.D1 / "overlay_manifest.npz"))
    ctl, cfg = R.control(CONTROL), dict(R.CHAIN)
    OUT.mkdir(parents=True, exist_ok=True)
    for g in range(FIRST, LAST + 1):
        f = OUT / f"g{g:03d}_{CONTROL}.json"
        if f.exists():
            continue
        w = P.overlay_window(g, sig, pu, man, 500)
        s = Stage()
        q = s.run("prep", R.prepare, w, ctl, g, geo)
        (a, m, c, ip, bits, _), _ = s.run("emit", R.emit_triplets, q, mc, P.NCH)
        aa, mm, cc = s.run("select", R.select_bit, q, a, m, c, bits, "full", "LRT")
        n_any = len(a); del a, m, c, ip, bits
        hits, start, msc, gi, _ = s.run("chain", R.chain_candidates, q, aa, mm, cc, cfg)
        r = s.run("finish", R.chain_finish, q, hits, start, msc, cfg)
        z = np.load(P.D2 / f"production/test/g{g:03d}/{CONTROL}.npz"); i = json.loads(str(z["meta"]))
        i2 = i["runs"]["full-LRT"]
        same = bool(np.array_equal(z["full-LRT/hits"], r["hits"]) and np.array_equal(z["full-LRT/nh"], r["nh"]) and i["n_triplets_any"] == n_any
                    and i2["n_triplets"] == len(aa) and i2["n_candidates"] == r["n_candidates"] and i2["n_kept"] == r["n_kept"])
        assert same, f"g{g} {CONTROL}: differs from the production file"
        st = {k: v for k, v in s.d.items() if k != "select"}
        tot = {k: sum(v[k] for v in st.values()) for k in ("wall", "user", "sys")}
        f.write_text(json.dumps({"g": g, "control": CONTROL, "threads": NT, "affinity": PROC.cpu_affinity(), "stages": s.d, "total": tot,
                                 "cpu_s": tot["user"] + tot["sys"], "finish_inner_wall": {k: float(v) for k, v in r["time"].items()},
                                 "n_triplets": len(aa), "n_kept": int(r["n_kept"]), "same_as_production": same, "peak_gb": P.peak_gb(),
                                 "end": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        print(f"g{g:03d} {CONTROL:8s} t{NT:<2d} CPU {tot['user'] + tot['sys']:7.1f} s (sys {tot['sys']:.1f})  wall {tot['wall']:7.1f} s  | "
              + "  ".join(f"{k} {v['user'] + v['sys']:.1f}/{v['wall']:.1f}" for k, v in s.d.items()) + f"  peak {P.peak_gb():.1f} GB", flush=True)
        del q, aa, mm, cc, hits, start, msc, r


if __name__ == "__main__":
    main()
