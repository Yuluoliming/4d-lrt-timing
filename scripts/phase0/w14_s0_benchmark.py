"""W1.4: 1-event benchmark of the compiled (numba), phi-sectorised full triplet enumeration.

Event    : ttbar_pu200 event 0 of the round-1 archive (rows shuffled on load), out-of-time pile-up folded in from
           event 1 (late hits t >= 25 ns, folded mod 25 ns) -- the steady-state readout window of a filled train.
Layers   : the six consecutive barrel triples P3-P4-S1 ... S4-L1-L2; every mid hit is enumerated (no sampling).
Accept.  : prompt (|d0| < 3, |z0| < 200 mm) for S0 only; LRT (|d0| < 300, |z0| < 500 mm) for S0, S3b, S4, S5.
Calib.   : tolerances from true triplets (charged pT > 1 GeV, first hit per layer, truth |d0| < 300 mm) of all
           25 events, as in round 2 (reviews/round2_fable/scripts/r2b_triplets.py).
Timing   : Gaussian smearing of the (folded) Geant4 time per scenario; pair test with chord distance, 1D long-strip
           term (sigma_d = |n.u| L/sqrt(12), evaluated exactly over the strip length: strips.chord_moments) and the
           asymmetric beta_min = 0.8 window.  S5 puts long-strip hits at their true along-strip position (sigma_along = 0).
Measured : wall time and process CPU time per scenario (after JIT warm-up), peak working set, and the counts.
Usage    : python -I scripts/phase0/w14_s0_benchmark.py   (env OFFSET4D_THREADS, default 16)
"""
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

from offset4d.constants import BARREL_LAYERS, BARREL_TRIPLES, INNER_TRIPLES, LONG_STRIP  # noqa: E402
from offset4d.io import EventTable, load_hits, readout_window  # noqa: E402
from offset4d.strips import along_dir, sigma_along  # noqa: E402
from offset4d.timing import SCENARIOS, measured_time  # noqa: E402
from offset4d.triplets import count_triple, fit3, layer_array  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "16"))
nb.set_num_threads(NTH)
SEED = 20261218
D = ROOT / "reviews/round1_fable/data/ttbar_pu200"
ACC = {"prompt": (3.0, 200.0), "LRT": (300.0, 500.0)}
proc = psutil.Process()
CPU_BUSY_START = psutil.cpu_percent(interval=2.0)   # other jobs on the machine (DEVIANT, WSL) at start
T0 = time.time()

HT = EventTable(str(D / "hits_s0_n25.parquet"), columns=["x", "y", "z", "true_x", "true_y", "true_z", "time",
                                                           "particle_id", "detector", "layer_id", "surface_id"])
PT = EventTable(str(D / "particles_s0_n25.parquet"), columns=["particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz"])
print(f"loaded tables in {time.time() - T0:.1f} s; numba threads {nb.get_num_threads()}")


def truth_of_hits(h, p):
    hp = p["particle_id"]
    so = np.argsort(hp)
    k = np.searchsorted(hp[so], h["particle_id"])
    k[k >= len(hp)] = 0
    ip = so[k]
    ok = hp[ip] == h["particle_id"]
    hx = helix_params(p["vx"], p["vy"], p["vz"], p["px"], p["py"], p["pz"], p["charge"])
    charged = np.abs(p["charge"]) > 0.5
    return {"ok": ok, "pt": np.where(ok, hx["pt"][ip], 0.0), "d0": np.where(ok, hx["abs_d0"][ip], 1e9),
            "z0": np.where(ok, hx["z0"][ip], 0.0), "q": ok & charged[ip]}


# ------------------------------------------------------------------ calibration on true triplets (25 events)
cal_rec = {T: [] for T in BARREL_TRIPLES}
for i in range(len(HT)):
    h = load_hits(HT, i)
    p = PT.load(i, shuffle=False)
    tr = truth_of_hits(h, p)
    first = {}
    for nm, (d, l) in BARREL_LAYERS.items():
        idx = np.where((h["detector"] == d) & (h["layer_id"] == l) & tr["q"] & (tr["pt"] > 1.0))[0]
        o = idx[np.lexsort((h["time"][idx], h["particle_id"][idx]))]
        u, k = np.unique(h["particle_id"][o], return_index=True)
        first[nm] = (u, o[k])
    for T in BARREL_TRIPLES:
        (ua, ha), (ub, hb), (uc, hc) = first[T[0]], first[T[1]], first[T[2]]
        com = np.intersect1d(np.intersect1d(ua, ub), uc)
        ia, im, io = ha[np.searchsorted(ua, com)], hb[np.searchsorted(ub, com)], hc[np.searchsorted(uc, com)]
        X = {c: h[c].astype(np.float64) for c in ("x", "y", "z")}
        pt, d0, dz, z0, od = fit3(X["x"][ia], X["y"][ia], X["z"][ia], X["x"][im], X["y"][im], X["z"][im],
                                  X["x"][io], X["y"][io], X["z"][io])
        cal_rec[T].append(np.vstack([pt, d0, dz, z0, od, tr["d0"][im], tr["z0"][im]]))
CAL = {}
print("\ncalibration (true triplets, truth |d0| < 300 mm): ptc, tolz, d0 margin, z0 margin, n")
for T in BARREL_TRIPLES:
    r = np.hstack(cal_rec[T])
    sel = r[5] < 300
    ptc = max(0.5, float(np.percentile(r[0][sel], 1.0)))
    tolz = float(np.percentile(np.abs(r[2][sel]), 99.0))
    md = float(np.percentile(np.abs(r[1][sel] - r[5][sel]), 99.0))
    mz = float(np.percentile(np.abs(r[3][sel] - r[6][sel]), 99.0))
    CAL[T] = (ptc, tolz, md, mz)
    print(f"   {'-'.join(T):10s} {ptc:7.3f} {tolz:8.3f} {md:8.3f} {mz:8.2f} {int(sel.sum()):7d}")
t_cal = time.time() - T0

# ------------------------------------------------------------------ the benchmark event with OOT folding
own, donor = load_hits(HT, 0), load_hits(HT, 1)
win = readout_window(own, donor)
n_hits = len(win["t_window"])
print(f"\nevent 0 window: {n_hits} hits ({win['oot'].mean():.3f} folded from event 1), calibration {t_cal:.1f} s")


def layer_arrays(sc, rng):
    out = {}
    det = win["detector"].astype(np.int64)
    long_ = np.isin(det, LONG_STRIP)
    if sc.true_along:
        x = np.where(long_, win["true_x"], win["x"]).astype(np.float64)
        y = np.where(long_, win["true_y"], win["y"]).astype(np.float64)
        z = np.where(long_, win["true_z"], win["z"]).astype(np.float64)
    else:
        x, y, z = (win[c].astype(np.float64) for c in ("x", "y", "z"))
    t, sig, keep = measured_time(sc, win["t_window"], det, win["surface_id"], x, y, z, rng)
    ux, uy, uz = along_dir(det, x, y)
    sal = sigma_along(det, sc.true_along)
    for nm, (d, l) in BARREL_LAYERS.items():
        m = (det == d) & (win["layer_id"] == l) & keep
        out[nm] = layer_array(x[m], y[m], z[m], t[m], sig[m], ux[m], uy[m], uz[m], sal[m])
    return out


def run(sc_name, acc):
    sc = SCENARIOS[sc_name]
    L = layer_arrays(sc, np.random.default_rng([SEED, 0xBE7C]))
    dmax, zmax = ACC[acc]
    res = {}
    c0 = proc.cpu_times()
    w0 = time.perf_counter()
    for T in BARREL_TRIPLES:
        o = count_triple(L[T[0]], L[T[1]], L[T[2]], CAL[T], dmax, zmax, use_time=sc.timed, ksig=sc.pair_k,
                         beta_min=sc.beta_min)
        res["-".join(T)] = {"n_mid": int(len(o)), "in_window_inner": int(o[:, 0].sum()), "in_window_outer": int(o[:, 1].sum()),
                            "doublets_inner": int(o[:, 2].sum()), "doublets_outer": int(o[:, 3].sum()),
                            "candidates": int(o[:, 4].sum()), "triplets": int(o[:, 5].sum()),
                            "supported_edges": int(o[:, 6].sum())}
    wall = time.perf_counter() - w0
    c1 = proc.cpu_times()
    cpu = (c1.user - c0.user) + (c1.system - c0.system)
    inner = sum(res["-".join(T)]["supported_edges"] for T in INNER_TRIPLES)
    tot = {k: sum(v[k] for v in res.values()) for k in ("candidates", "triplets", "supported_edges")}
    print(f"   {sc_name:4s} {acc:6s} wall {wall:8.2f} s  cpu {cpu:9.1f} s  candidates {tot['candidates']:.3e}  "
          f"triplets {tot['triplets']:.3e}  supported edges {tot['supported_edges']:.3e} (inner 4: {inner:.3e})")
    return {"scenario": sc_name, "acceptance": acc, "wall_s": wall, "cpu_s": cpu, "triples": res, "totals": tot,
            "inner_supported_edges": inner, "peak_wset_gb": proc.memory_info().peak_wset / 1e9}


# JIT warm-up on a tiny problem, timed separately
w0 = time.perf_counter()
_tiny = layer_arrays(SCENARIOS["S3b"], np.random.default_rng(1))
for T in BARREL_TRIPLES[:1]:
    count_triple(_tiny[T[0]][:50], _tiny[T[1]][:50], _tiny[T[2]][:50], CAL[T], 300.0, 500.0, use_time=True, beta_min=0.8)
    count_triple(_tiny[T[0]][:50], _tiny[T[1]][:50], _tiny[T[2]][:50], CAL[T], 300.0, 500.0, use_time=False, beta_min=None)
t_jit = time.perf_counter() - w0
print(f"JIT compile / cache load: {t_jit:.1f} s\n")

RUNS = [run("S0", "prompt"), run("S0", "LRT"), run("S3b", "LRT"), run("S4", "LRT"), run("S5", "LRT")]
by = {(r["scenario"], r["acceptance"]): r for r in RUNS}
s0 = by[("S0", "LRT")]

# ------------------------------------------------------------------ extrapolation and the pre-registered decision
N_EV = 500
ENDCAP_FACTOR = 3.0          # round-3 estimate (r3d_derived.log): barrel + endcaps ~ 3x the barrel cost; not measured
WALL_BUDGET_H = 24.0         # decision rule frozen in configs/prereg_v3_1.json
cpu_h_barrel = s0["cpu_s"] * N_EV / 3600
cpu_h_full = cpu_h_barrel * ENDCAP_FACTOR
wall_h_full = cpu_h_full / NTH
decision = "full_500" if wall_h_full <= WALL_BUDGET_H else "fixed_subset"
print(f"\nS0 LRT, 1 event, barrel: wall {s0['wall_s']:.1f} s on {NTH} threads, CPU {s0['cpu_s']:.0f} s "
      f"({s0['cpu_s']/3600:.3f} CPU-h)")
print(f"500 events: barrel {cpu_h_barrel:.1f} CPU-h; x{ENDCAP_FACTOR:.0f} for barrel+endcaps (estimate) {cpu_h_full:.1f} CPU-h "
      f"= {wall_h_full:.1f} h wall on {NTH} threads -> decision: {decision} (budget {WALL_BUDGET_H} h wall)")
for k in ("S3b", "S4", "S5"):
    r = by[(k, "LRT")]
    print(f"   {k}: inner supported edges S0/{k} = {s0['inner_supported_edges'] / max(r['inner_supported_edges'], 1):.2f}x, "
          f"all six triples = {s0['totals']['supported_edges'] / max(r['totals']['supported_edges'], 1):.2f}x "
          "(no retention constraint: not a STOP #3 number)")
peak = proc.memory_info().peak_wset / 1e9
print(f"peak working set {peak:.2f} GB; total runtime {time.time() - T0:.0f} s")
out = {"event": "ttbar_pu200 round-1 archive event 0 (+ event 1 folded OOT)", "hits_in_window": int(n_hits),
       "oot_fraction": float(win["oot"].mean()), "threads": NTH, "jit_s": t_jit, "calibration": {"-".join(k): v for k, v in CAL.items()},
       "runs": RUNS, "s0_lrt_cpu_s": s0["cpu_s"], "s0_lrt_wall_s": s0["wall_s"], "extrapolation": {
           "events": N_EV, "endcap_factor_estimate": ENDCAP_FACTOR, "cpu_h_barrel": cpu_h_barrel, "cpu_h_full": cpu_h_full,
           "wall_h_full_on_threads": wall_h_full, "wall_budget_h": WALL_BUDGET_H, "decision": decision},
       "peak_wset_gb": peak, "cpu": {"logical": psutil.cpu_count(), "busy_percent_at_start": CPU_BUSY_START,
               "busy_percent_at_end": psutil.cpu_percent(interval=1.0)},
       "note": "barrel only; endcap and barrel-endcap transitions are not enumerated in the prototype"}
(ROOT / "outputs/phase0/w14").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs/phase0/w14/s0_benchmark.json").write_text(json.dumps(out, indent=1))
print("wrote outputs/phase0/w14/s0_benchmark.json")
