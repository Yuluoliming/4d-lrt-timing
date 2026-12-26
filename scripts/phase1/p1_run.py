"""P1.3 production: every scenario of groups A (25) and B (11) x {full-hit, residual} x {prompt, LRT} on
  500 overlay windows (signal g = 50 k + rank of event_id in block k; K_g pile-up rows of the frozen manifest; late hits
  of window g+1 folded in), with truth seeds and TOF pairs of the H -> ss daughters, and
  100 ttbar_pu200 windows (event j in time + event j+1 late, folded).
One compressed npz per window in data/phase1/events/ (resumable: existing files are skipped; written atomically).
Usage: python -I scripts/phase1/p1_run.py [signal|ttbar|all] [first] [last]     (env OFFSET4D_THREADS, default 16)
"""
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
import numba as nb  # noqa: E402

from offset4d.p1event import MapCal, process  # noqa: E402
from offset4d.window import Store, overlay_window, ttbar_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "16"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
D1 = ROOT / "data/phase1"
EV = D1 / "events"
EV.mkdir(parents=True, exist_ok=True)
mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
PC = ["particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "gen_status", "from36"]


class Signal:
    def __init__(self):
        self.h = [Store(D1 / f"signal_hp_pu0_n500/compact/block_{k}/hits", salt=0x5160 + k) for k in range(10)]
        self.p = []
        for k in range(10):
            d = D1 / f"signal_hp_pu0_n500/compact/block_{k}/particles"
            c = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in PC}
            off = np.load(d / "off.npy"); eid = np.load(d / "event_id.npy")
            assert np.array_equal(eid, self.h[k].event_id) and np.all(np.diff(eid) > 0)
            self.p.append((c, off, eid))

    def row(self, g):
        return self.h[g // 50].row(g % 50)

    def particles(self, g):
        c, off, eid = self.p[g // 50]
        i = g % 50
        return {n: np.asarray(v[off[i]:off[i + 1]]) for n, v in c.items()}, int(eid[i])


def save(path, res, meta):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in res.items()}, **meta)
    os.replace(tmp, path)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    last = int(sys.argv[3]) if len(sys.argv) > 3 else None
    jobs = []
    if what in ("signal", "all"):
        jobs += [("sig", g) for g in range(first, 500 if last is None else last + 1)]
    if what in ("ttbar", "all"):
        jobs += [("tt", j) for j in range(first if what == "ttbar" else 0, 100 if (last is None or what == "all") else last + 1)]
    sig = Signal()
    pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    man = dict(np.load(D1 / "overlay_manifest.npz"))
    tt = Store(D1 / "ttbar_pu200_n100/compact/hits", salt=0x77)
    todo = [(k, i) for k, i in jobs if not (EV / f"{k}_{i:03d}.npz").exists()]
    print(f"{len(jobs)} windows requested, {len(todo)} to do, threads {NTH}", flush=True)
    t_start = time.time(); done = 0; failed = []
    for kind, i in todo:
        t0 = time.time()
        try:
            if kind == "sig":
                w = overlay_window(i, sig, pu, man, 500)
                parts, eid = sig.particles(i)
                res = process(w, mc, i, NCH, parts)
                meta = {"kind": "sig", "g": i, "event_id": eid, "block": i // 50, "K": int(man["K"][i]), "N": int(man["N"][i])}
            else:
                w = ttbar_window(i, tt)
                res = process(w, mc, 100000 + i, NCH)
                meta = {"kind": "tt", "j": i, "event_id": int(tt.event_id[i])}
            save(EV / f"{kind}_{i:03d}.npz", res, meta)
        except Exception:
            failed.append((kind, i))
            print(f"FAILED {kind} {i}\n{traceback.format_exc()}", flush=True)
            continue
        done += 1
        el = time.time() - t_start
        eta = el / done * (len(todo) - done) / 3600
        ns = len(res.get("seed_triple", []))
        print(f"{kind} {i:3d}: {time.time() - t0:6.1f} s, hits {res['n_hits']}, seeds {ns}, "
              f"A {res['t_groupA']:.1f} s B {res['t_groupB']:.1f} s | {done}/{len(todo)}, ETA {eta:.1f} h", flush=True)
    print(f"finished: {done} written, failed {failed}, {(time.time() - t_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
