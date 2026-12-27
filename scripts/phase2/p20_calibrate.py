"""P2.0: the layer-triple map recalibrated with endcap long-strip space points (offset4d.spacepoints): identical recipe
to scripts/phase1/p1_calibrate.py (copied, Phase 1 file unchanged) except that every event first goes through
spacepoints.build, so the endcap long-strip layers carry 2D space points (module mid-plane, intersection of the two
stereo strips) instead of strip centres, with sigma_along = spacepoints.SP_SIGMA_ALONG in the time model only.
Outputs: outputs/phase2/calibration/map_cal_sp.json / .npz.  Usage: python -I scripts/phase2/p20_calibrate.py
Phase 1 docstring follows.

P1.2: full-detector layer-triple map and its geometric tolerances, from truth on the 100 ttbar_pu200 reference
events (never the signal sample).

True triplets (prereg triplet_calibration): charged particles with truth pT > 1 GeV and truth |d0| < 300 mm (helix
from the production vertex, 3 T), first hit per layer, layers in the time order of those hits; every 3 consecutive
layers form a true triplet.  Map: layer triples with >= 20 true triplets (offset4d.layers.build_map).
Per mapped triple (prereg recipe, same as Phase 0): ptc = max(0.5, 1st percentile of fitted pT), tolz = 99th
percentile |dz|, d0 / z0 margins = 99th percentiles |fit - truth|.
Per edge pair (B, C): z windows = max(500 mm, 1.1 x the 99.95th percentile |dz| of true inner / outer doublets);
phi window = max(0.60 rad, 1.1 x the 99.95th percentile |dphi|).
Check: fraction of the true triplets of each mapped triple that the compiled kernel keeps in S0 (prompt and LRT
acceptance) -- the geometric seeding efficiency of the calibration itself.
Outputs: outputs/phase1/calibration/map_cal.json (+ .npz for the code), layer_geometry.json.
Usage: python -I scripts/phase1/p1_calibrate.py
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.constants import KPT  # noqa: E402
from offset4d.layers import (LAYER_DET, LAYER_IS_BARREL, LAYER_NAMES, MAP_D0_MAX, MAP_MIN_COUNT,  # noqa: E402
                             MAP_MIN_KERNEL_EFF, MAP_PT_MIN, N_LAYERS, build_map, consecutive_triples,
                             first_hits_by_layer, region_of_pair)
from offset4d.scenarios_p1 import Layout, unpack  # noqa: E402
from offset4d.strips import along_dir, sigma_along  # noqa: E402
from offset4d.triplets import fit3, seed_masks  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store  # noqa: E402
from offset4d.spacepoints import SP_SIGMA_ALONG, build as sp_build, load_default  # noqa: E402

T0 = time.time()
D = ROOT / "data/phase1/ttbar_pu200_n100/compact"
OUT = ROOT / "outputs/phase2/calibration"
GEO = load_default(ROOT)
_HT = None
OUT.mkdir(parents=True, exist_ok=True)
class _SPStore:
    """Store whose rows are space-point events (cached)."""

    def __init__(self, st):
        self.st = st; self.cache = {}

    def __len__(self):
        return len(self.st)

    def row(self, j):
        if j not in self.cache:
            h = self.st.row(j)
            h["t_window"] = h["t"].astype(np.float64)
            self.cache[j] = sp_build(h, GEO)[0]
        return self.cache[j]


HT = _SPStore(Store(D / "hits", salt=0x77))
P = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
Poff = np.load(D / "particles/off.npy")
DZ0, DPHI0 = 500.0, 0.60


def truth_of_hits(h, j):
    a, b = Poff[j], Poff[j + 1]
    pid = P["particle_id"][a:b].astype(np.int64)
    hx = helix_params(*(P[c][a:b] for c in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
    so = np.argsort(pid)
    k = np.clip(np.searchsorted(pid[so], h["pid"]), 0, len(pid) - 1)
    ip = so[k]
    ok = pid[ip] == h["pid"]
    q = np.abs(P["charge"][a:b][ip]) > 0.5
    return ok & q, np.where(ok, hx["pt"][ip], 0), np.where(ok, hx["abs_d0"][ip], 1e9), np.where(ok, hx["z0"][ip], 0)


# ------------------------------------------------------------------------------------ pass 1: true triplets
counts = Counter()
rec = {}          # (A,B,C) -> list of arrays
geo = {k: [] for k in range(N_LAYERS)}
events = []
for j in range(len(HT)):
    h = HT.row(j)
    good, pt, d0, z0 = truth_of_hits(h, j)
    lid = h["lid"].astype(np.int64)
    for k in range(N_LAYERS):
        m = lid == k
        if m.any():
            r = np.hypot(h["x"][m], h["y"][m]); geo[k].append((np.percentile(r, [0.5, 99.5]), np.percentile(h["z"][m], [0.5, 99.5]), int(m.sum())))
    sel = good & (pt > MAP_PT_MIN) & (d0 < MAP_D0_MAX)
    ps, ls, hs, ts = first_hits_by_layer(h["pid"], lid, h["t"].astype(np.float64), sel)
    tr = consecutive_triples(ps, ls, hs)
    X = {c: h[c].astype(np.float64) for c in ("x", "y", "z")}
    a, b, c = tr[:, 3], tr[:, 4], tr[:, 5]
    with np.errstate(all="ignore"):
        fpt, fd0, fdz, fz0, ford = fit3(X["x"][a], X["y"][a], X["z"][a], X["x"][b], X["y"][b], X["z"][b], X["x"][c], X["y"][c], X["z"][c])
    phi = np.arctan2(X["y"], X["x"])
    wrap = lambda v: (v + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
    arr = np.stack([fpt, fd0, fdz, fz0, d0[b], z0[b], np.abs(X["z"][a] - X["z"][b]), np.abs(X["z"][c] - X["z"][b]),
                    np.abs(wrap(phi[a] - phi[b])), np.abs(wrap(phi[c] - phi[b]))], 1)
    for t3, row in zip(map(tuple, tr[:, :3]), arr):
        counts[t3] += 1
        rec.setdefault(t3, []).append(row)
    events.append((j, tr))
print(f"pass 1: {sum(counts.values())} true consecutive triplets in {len(HT)} events, {len(counts)} layer triples, "
      f"{time.time() - T0:.0f} s", flush=True)

DPHI_LO, DPHI_HI = 0.60, 1.00


def tables(trip_list):
    """CAL (K, 10), outer windows per triple, pair list for a list of layer triples."""
    sub = Counter({t: counts[t] for t in trip_list})
    mp = build_map(sub, min_count=1)
    TRl = mp["triples"]
    CALl = np.zeros((len(TRl), 10)); rows = []
    for i, t3 in enumerate(TRl):
        r = np.array(rec[t3])
        nonfin = float(np.mean(~np.isfinite(r[:, :4]).all(1)))
        r = r[np.isfinite(r[:, :4]).all(1)]
        ptc = max(0.5, float(np.percentile(r[:, 0], 1.0)))
        tolz = float(np.percentile(np.abs(r[:, 2]), 99.0))
        md = float(np.percentile(np.abs(r[:, 1] - r[:, 4]), 99.0))
        mz = float(np.percentile(np.abs(r[:, 3] - r[:, 5]), 99.0))
        prim = mp["primary"][(t3[1], t3[2])] == t3[0]
        dzi = max(DZ0, 1.1 * float(np.percentile(r[:, 6], 99.95)))
        dpi = float(np.clip(1.1 * np.percentile(r[:, 8], 99.95), DPHI_LO, DPHI_HI))
        CALl[i] = [ptc, tolz, 300.0 + md, 500.0 + mz, 3.0 + md, 200.0 + mz, KPT / ptc, float(prim), dpi, dzi]
        rows.append({"triple": [LAYER_NAMES[x] for x in t3], "n_true": int(counts[t3]), "ptc": ptc, "tolz": tolz,
                     "d0_margin": md, "z0_margin": mz, "primary": bool(prim), "frac_degenerate_fit": nonfin,
                     "dphi_in": dpi, "dz_in": dzi,
                     "frac_outside_dphi_in": float(np.mean(r[:, 8] >= dpi)), "frac_outside_dz_in": float(np.mean(r[:, 6] >= dzi))})
    PAIRSl = sorted(mp["pairs"])
    DPO = np.zeros(len(TRl)); DZO = np.zeros(len(TRl)); prow = []
    for (b, c) in PAIRSl:
        ii = [TRl.index((a, b, c)) for a in mp["pairs"][(b, c)]]
        allr = np.concatenate([np.array(rec[TRl[i]]) for i in ii])
        dzo = max(DZ0, 1.1 * float(np.percentile(allr[:, 7], 99.95)))
        dpo = float(np.clip(1.1 * np.percentile(allr[:, 9], 99.95), DPHI_LO, DPHI_HI))
        DPO[ii], DZO[ii] = dpo, dzo
        prow.append({"pair": [LAYER_NAMES[b], LAYER_NAMES[c]], "B": int(b), "C": int(c),
                     "inner_layers": [LAYER_NAMES[a] for a in mp["pairs"][(b, c)]], "triple_rows": [int(i) for i in ii],
                     "dphi_out": dpo, "dz_out": dzo, "region": region_of_pair(b, c),
                     "frac_outside_out": float(np.mean((allr[:, 9] >= dpo) | (allr[:, 7] >= dzo)))})
    return TRl, CALl, DPO, DZO, PAIRSl, rows, prow, mp


def efficiency(TRl, CALl, DPO, DZO):
    L = Layout(["S0"])
    eff = np.zeros((len(TRl), 3))
    idx = {t: i for i, t in enumerate(TRl)}
    for j, tr in events:
        sel = np.array([tuple(t) in idx for t in tr[:, :3]], bool)
        tr = tr[sel]
        if not len(tr):
            continue
        k = np.array([idx[tuple(t)] for t in tr[:, :3]])
        h = HT.row(j)
        det = h["det"].astype(np.int64)
        x, y, z = (h[c].astype(np.float64) for c in ("x", "y", "z"))
        ux, uy, uz = along_dir(det, x, y)
        X = np.stack([x, y, z, np.arctan2(y, x), ux, uy, uz, np.where(h["is_sp"], SP_SIGMA_ALONG, sigma_along(det))], 1)
        n = len(x)
        T = np.full((n, 1), np.nan); SG = np.full((n, 1), np.nan)
        KEEP = L.keep_words([np.ones(n, bool)], np.ones(n, bool))
        mk = seed_masks(X, T, SG, KEEP, L.SCM, L.k, L.slack, tr[:, 3], tr[:, 4], tr[:, 5], k, CALl, DPO, DZO)
        bits = unpack(mk, 4)
        np.add.at(eff, (k, 0), 1)
        np.add.at(eff, (k, 1), bits[:, L.bit("S0", "full", "LRT")])
        np.add.at(eff, (k, 2), bits[:, L.bit("S0", "full", "prompt")])
    return eff[:, 1] / np.maximum(eff[:, 0], 1), eff[:, 2] / np.maximum(eff[:, 0], 1)


cand = [t for t, n in counts.items() if n >= MAP_MIN_COUNT]
TR, CAL, DPO, DZO, PAIRS, cal_rows, pair_rows, MAP = tables(cand)
effL, _ = efficiency(TR, CAL, DPO, DZO)
dropped = [{"triple": [LAYER_NAMES[x] for x in t], "n_true": int(counts[t]), "kernel_eff_LRT": float(e)}
           for t, e in zip(TR, effL) if e < MAP_MIN_KERNEL_EFF]
keep = [t for t, e in zip(TR, effL) if e >= MAP_MIN_KERNEL_EFF]
TR, CAL, DPO, DZO, PAIRS, cal_rows, pair_rows, MAP = tables(keep)
effL, effP = efficiency(TR, CAL, DPO, DZO)
for i, r in enumerate(cal_rows):
    r["kernel_eff_LRT"] = float(effL[i]); r["kernel_eff_prompt_all_d0"] = float(effP[i])
n_all = sum(counts.values())
cov = sum(counts[t] for t in TR) / n_all
geom = {LAYER_NAMES[k]: {"det": int(LAYER_DET[k]), "barrel": bool(LAYER_IS_BARREL[k]),
                         "r_mm": [float(np.min([g[0][0] for g in v])), float(np.max([g[0][1] for g in v]))],
                         "z_mm": [float(np.min([g[1][0] for g in v])), float(np.max([g[1][1] for g in v]))],
                         "hits_per_event": float(np.sum([g[2] for g in v]) / len(HT))} for k, v in geo.items() if v}
(OUT / "layer_geometry_sp.json").write_text(json.dumps(geom, indent=1))
summary = {"space_points": "endcap long strips: offset4d.spacepoints (P2.0)", "sample": "ttbar_pu200 shard 0, 100 events (Release 1), all hits of each event", "selection":
           {"pt_min_gev": MAP_PT_MIN, "abs_d0_max_mm": MAP_D0_MAX, "charged": True, "first_hit_per_layer": True},
           "n_true_triplets": n_all, "n_layer_triples_seen": len(counts), "map_min_count": MAP_MIN_COUNT,
           "map_min_kernel_eff": MAP_MIN_KERNEL_EFF, "dropped_low_efficiency": dropped,
           "dropped_true_triplet_frac": sum(d["n_true"] for d in dropped) / n_all,
           "n_mapped_triples": len(TR), "n_edge_pairs": len(PAIRS), "coverage": cov,
           "weighted_kernel_eff_LRT": float(np.sum(effL * np.array([counts[t] for t in TR])) / sum(counts[t] for t in TR)),
           "regions": {g: sum(1 for p in pair_rows if p["region"] == g) for g in ("barrel", "endcap", "transition")},
           "triples": cal_rows, "pairs": pair_rows, "seconds": time.time() - T0}
(OUT / "map_cal_sp.json").write_text(json.dumps(summary, indent=1))
np.savez(OUT / "map_cal_sp.npz", triples=np.array(TR), CAL=CAL, DPHIOUT=DPO, DZOUT=DZO,
         pairs=np.array(PAIRS), counts=np.array([counts[t] for t in TR]))
print(f"map: {len(TR)} triples on {len(PAIRS)} edge pairs ({summary['regions']}), coverage {cov:.4f}; dropped "
      f"{len(dropped)} triples (eff < {MAP_MIN_KERNEL_EFF}) = {summary['dropped_true_triplet_frac']:.4f} of true triplets")
for d in dropped:
    print(f"  dropped {'-'.join(d['triple']):14s} n {d['n_true']:6d} effL {d['kernel_eff_LRT']:.3f}")
e = np.array([[r["n_true"], r["kernel_eff_LRT"]] for r in cal_rows])
print(f"S0 LRT kernel efficiency on calibration triplets: weighted {np.sum(e[:,0]*e[:,1])/e[:,0].sum():.4f}, "
      f"min {e[:,1].min():.4f}")
for r in sorted(cal_rows, key=lambda r: -r["n_true"])[:80]:
    print(f"  {'-'.join(r['triple']):14s} n {r['n_true']:7d} ptc {r['ptc']:5.2f} tolz {r['tolz']:7.2f} md {r['d0_margin']:6.2f} "
          f"mz {r['z0_margin']:7.2f} prim {int(r['primary'])} effL {r['kernel_eff_LRT']:.3f} "
          f"dphi_in {r['dphi_in']:.2f} dz_in {r['dz_in']:.0f}")
print(f"done in {time.time() - T0:.0f} s")
