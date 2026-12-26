"""P2.0 step 4: combinatorics with endcap long-strip space points.

Per window: spacepoints.build, then the Phase 1 kernel (p1event.run_group) with the space-point map
(outputs/phase2/calibration/map_cal_sp.npz) for group A' = S0, S2_50, S3b, S4, S5_center (measured positions) and
group B' = S5 (long strips and space points at their true position, sigma_along = 0).  Times: the Phase 1 CRN time model
per hit (timing.measured_time_crn, same event key), then spacepoints.combine_times for each space point (mean time,
sigma / sqrt 2, keep = keep_1 & keep_2).  The hit-level reference is the Phase 1 production file of the same window
(data/phase1/events/{sig,tt}_NNN.npz, Phase 1 map, strip centres).
Output: data/phase2/p20_sp_counts/{sig,tt}_NNN.npz
Usage: python -I scripts/phase2/p20_sp_counts.py signal|ttbar FIRST LAST [STEP]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
import numba as nb  # noqa: E402

from offset4d.constants import LONG_STRIP  # noqa: E402
from offset4d.p1event import MapCal, run_group  # noqa: E402
from offset4d.scenarios_p1 import Layout  # noqa: E402
from offset4d.spacepoints import SP_SIGMA_ALONG, build, combine_times, load_default  # noqa: E402
from offset4d.strips import along_dir, sigma_along  # noqa: E402
from offset4d.timing import crn_draws, measured_time_crn  # noqa: E402
from offset4d.window import Store, overlay_window, ttbar_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "12"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
D1 = ROOT / "data/phase1"
OUT = ROOT / "data/phase2/p20_sp_counts"
OUT.mkdir(parents=True, exist_ok=True)
MC2 = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
GEO = load_default(ROOT)
LAY_A = Layout(["S0", "S2_50", "S3b", "S4", "S5_center"])
LAY_B = Layout(["S5"])


def per_hit(lay, w, x, y, z, event_key):
    n = len(x)
    det = w["det"].astype(np.int64)
    draws = crn_draws(n, event_key)
    T = np.empty((n, lay.NS)); SG = np.empty((n, lay.NS)); K = np.empty((n, lay.NS), bool)
    for s, sc in enumerate(lay.sc):
        T[:, s], SG[:, s], K[:, s] = measured_time_crn(sc, w["t_window"], det, w["mod"], x, y, z, draws)
    return T, SG, K


def X_of(w2, det, x, y, z, true_along):
    ux, uy, uz = along_dir(det, x, y)
    sal = np.where(w2["is_sp"], 0.0 if true_along else SP_SIGMA_ALONG, sigma_along(det, true_along))
    return np.ascontiguousarray(np.stack([x, y, z, np.arctan2(y, x), ux, uy, uz, sal], 1))


def run_one(w, event_key):
    t0 = time.perf_counter()
    det0 = w["det"].astype(np.int64)
    x0, y0, z0 = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    long0 = np.isin(det0, LONG_STRIP)
    xb0, yb0, zb0 = (np.where(long0, w[t], v).astype(np.float64) for t, v in (("tx", x0), ("ty", y0), ("tz", z0)))
    hA = per_hit(LAY_A, w, x0, y0, z0, event_key)
    hB = per_hit(LAY_B, w, xb0, yb0, zb0, event_key)
    w2, info = build(w, GEO)
    det = w2["det"].astype(np.int64); lid = w2["lid"].astype(np.int64)
    x, y, z = (w2[c].astype(np.float64) for c in ("x", "y", "z"))
    long_ = np.isin(det, LONG_STRIP)
    xb, yb, zb = (np.where(long_, w2[t], v).astype(np.float64) for t, v in (("tx", x), ("ty", y), ("tz", z)))
    unused = ~w2["used"].astype(bool)
    res = {}
    for tag, lay, (T, SG, K), X in (("A", LAY_A, hA, X_of(w2, det, x, y, z, False)), ("B", LAY_B, hB, X_of(w2, det, xb, yb, zb, True))):
        T2, SG2, K2 = combine_times(T, SG, K, w2)
        KEEP = lay.keep_words([K2[:, s] for s in range(lay.NS)], unused)
        t1 = time.perf_counter()
        c, s = run_group(lay, X, np.ascontiguousarray(T2), np.ascontiguousarray(SG2), KEEP, lid, MC2, NCH)
        res[f"counts{tag}"] = c; res[f"secs{tag}"] = s; res[f"t_group{tag}"] = time.perf_counter() - t1
    res.update({"n_rows": len(x), "n_sp": info["n_sp"], "n_true_sp": info["n_true_sp"], "n_ec_hits": info["n_ec_hits"],
                "n_hits_orig": len(x0), "t_total": time.perf_counter() - t0})
    return res


def main():
    sample, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    if sample == "signal":
        sys.path.insert(0, str(ROOT / "scripts/phase1"))
        from p1_controls import Signal  # noqa: E402
        sig = Signal()
        pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
        man = dict(np.load(D1 / "overlay_manifest.npz"))
        todo = [(f"sig_{g:03d}", lambda g=g: overlay_window(g, sig, pu, man, 500), g) for g in range(a, b + 1, step)]
    else:
        tt = Store(D1 / "ttbar_pu200_n100/compact/hits", salt=0x77)
        todo = [(f"tt_{j:03d}", lambda j=j: ttbar_window(j, tt), 100000 + j) for j in range(a, b + 1, step)]
    for name, mk, key in todo:
        if (OUT / f"{name}.npz").exists():
            continue
        res = run_one(mk(), key)
        np.savez_compressed(OUT / f"{name}.npz", **{k: np.asarray(v) for k, v in res.items()},
                            namesA=np.array(LAY_A.names), namesB=np.array(LAY_B.names))
        print(f"{name}: rows {res['n_rows']} (hits {res['n_hits_orig']}, SP {res['n_sp']}), A {res['t_groupA']:.1f} s, "
              f"B {res['t_groupB']:.1f} s, total {res['t_total']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
