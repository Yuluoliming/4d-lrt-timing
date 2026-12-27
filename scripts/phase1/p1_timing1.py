"""P1.2: 1-event full-detector timing (overlay signal event 0) against the Phase 0 estimate.

(a) S0 alone (both pipelines, both acceptances) on the six Phase 0 barrel triples (primary inner layer only)
(b) S0 alone on the full map (barrel + endcaps + transitions, all inner layers of every edge pair)
    -> measured endcap factor = CPU(b) / CPU(a)   (Phase 0 assumed 3)
(c) the production pass: groups A (25 scenarios) and B (11 scenarios) x 2 pipelines x 2 acceptances, full map
Extrapolation to 500 signal + 100 ttbar events on the same threads, against the frozen S0 rule (24 h wall for S0).
Output: outputs/phase1/timing1.json
Usage: python -I scripts/phase1/p1_timing1.py   (env OFFSET4D_THREADS, default 16)
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
import numba as nb  # noqa: E402

from offset4d.layers import LAYER_NAMES, NAME_TO_LID  # noqa: E402
from offset4d.p1event import MapCal, _X, process, run_group, scenario_arrays  # noqa: E402
from offset4d.scenarios_p1 import Layout  # noqa: E402
from offset4d.window import Store, overlay_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "16"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
proc = psutil.Process()
busy0 = psutil.cpu_percent(interval=2.0)
D1 = ROOT / "data/phase1"
mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
sig = [Store(D1 / f"signal_hp_pu0_n500/compact/block_{k}/hits", salt=0x5160 + k) for k in range(2)]


class Sig:
    def row(self, g):
        return sig[g // 50].row(g % 50)


pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
man = dict(np.load(D1 / "overlay_manifest.npz"))
w = overlay_window(0, Sig(), pu, man, 500)
n = len(w["t"])
print(f"window: {n} hits, OOT {w['oot'].mean():.3f}, owners {np.bincount(w['owner'])}, threads {NTH}, CPU busy {busy0}%", flush=True)

det = w["det"].astype(np.int64); lid = w["lid"].astype(np.int64)
x, y, z = (w[c].astype(np.float64) for c in ("x", "y", "z"))
X = _X(det, x, y, z, False)
L0 = Layout(["S0"])
arr0 = scenario_arrays(L0, w, x, y, z, 0)

# barrel-only map: the six Phase 0 triples, primary inner layer only
bar = copy.copy(mc)
bt = [("P3", "P4", "S1"), ("P4", "S1", "S2"), ("S1", "S2", "S3"), ("S2", "S3", "S4"), ("S3", "S4", "L1"), ("S4", "L1", "L2")]
bar.pairs = [(NAME_TO_LID[b], NAME_TO_LID[c]) for _, b, c in bt]
bar.pair_rows = {(NAME_TO_LID[t[1]], NAME_TO_LID[t[2]]): [mc.tidx[tuple(NAME_TO_LID[v] for v in t)]] for t in bt}

# JIT warm-up
small = np.where(np.isin(lid, [NAME_TO_LID[v] for v in ("P3", "P4", "S1")]))[0][:3000]
w0 = time.perf_counter()
ws = {k: v[small] for k, v in w.items()}
xs, ys, zs = x[small], y[small], z[small]
LA = Layout(["S0", "S3b"])
run_group(LA, _X(det[small], xs, ys, zs, False), *scenario_arrays(LA, ws, xs, ys, zs, 1), lid[small], bar, NCH)
t_jit = time.perf_counter() - w0


def timed(label, fn):
    c0 = proc.cpu_times(); t0 = time.perf_counter()
    r = fn()
    wall = time.perf_counter() - t0; c1 = proc.cpu_times()
    cpu = (c1.user - c0.user) + (c1.system - c0.system)
    print(f"{label:38s} wall {wall:8.1f} s  CPU {cpu:9.1f} s", flush=True)
    return r, wall, cpu


(cb, sb), wall_b, cpu_b = timed("S0 alone, Phase 0 barrel triples", lambda: run_group(L0, X, *arr0, lid, bar, NCH))
(cf, sf), wall_f, cpu_f = timed("S0 alone, full map", lambda: run_group(L0, X, *arr0, lid, mc, NCH))
res, wall_p, cpu_p = timed("production pass (groups A + B)", lambda: process(w, mc, 0, NCH))
factor = cpu_f / cpu_b
regions = {}
for ip, (b, c) in enumerate(mc.pairs):
    from offset4d.layers import region_of_pair
    g = region_of_pair(b, c)
    regions.setdefault(g, [0.0, 0.0, 0])
    regions[g][0] += sf[ip]; regions[g][1] += res["secsA"][ip] + res["secsB"][ip]; regions[g][2] += 1
N_SIG, N_TT = 500, 100
cpu_s0_500 = cpu_f * N_SIG
rule_wall_h = cpu_b * 3.0 * N_SIG / NTH / 3600          # the frozen rule's own estimate, with this event's barrel CPU
s0_wall_h = cpu_s0_500 / NTH / 3600
prod_wall_h = wall_p * (N_SIG + N_TT) / 3600
out = {"event": "overlay signal event 0 (block 0 event 0 + K_0 pile-up rows; donor event 1)", "hits": n,
       "oot_frac": float(w["oot"].mean()), "threads": NTH, "cpu_busy_percent_start": busy0, "jit_s": t_jit,
       "s0_barrel_phase0_triples": {"wall_s": wall_b, "cpu_s": cpu_b},
       "s0_full_map": {"wall_s": wall_f, "cpu_s": cpu_f, "pairs": len(mc.pairs), "triples": len(mc.triples)},
       "endcap_factor_measured": factor, "endcap_factor_phase0_assumed": 3.0,
       "production_pass": {"wall_s": wall_p, "cpu_s": cpu_p, "t_groupA": res["t_groupA"], "t_groupB": res["t_groupB"],
                           "t_prep": res["t_prep"]},
       "seconds_by_region": {g: {"S0_alone_s": v[0], "production_s": v[1], "pairs": v[2]} for g, v in regions.items()},
       "extrapolation": {"S0_full_map_500_events_wall_h": s0_wall_h, "frozen_rule_estimate_wall_h": rule_wall_h,
                         "budget_wall_h": 24.0, "decision_S0": "full_500" if s0_wall_h <= 24.0 else "fixed_subset",
                         "production_600_events_wall_h": prod_wall_h},
       "s0_supported_edges_LRT_full": {"barrel_phase0": int(cb[:, 3, 3].sum()), "full_map": int(cf[:, 3, 3].sum())},
       "top_pairs_S0_alone": [{"pair": f"{LAYER_NAMES[mc.pairs[i][0]]}->{LAYER_NAMES[mc.pairs[i][1]]}", "inner": len(mc.pair_rows[mc.pairs[i]]),
                               "S0_alone_s": float(sf[i]), "production_s": float(res["secsA"][i] + res["secsB"][i]),
                               "S0_LRT_triplets": int(cf[i, 2, 1])} for i in np.argsort(-sf)[:20]],
       "earlier_run_without_sz_prefilter": {"note": "same event, kernel before the exact s-z pre-filter (stopped)",
                                            "s0_barrel_cpu_s": 433.5, "s0_full_map_cpu_s": 5499.7, "s0_full_map_wall_s": 510.8},
       "peak_wset_gb": proc.memory_info().peak_wset / 1e9}
(ROOT / "outputs/phase1/timing1.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
