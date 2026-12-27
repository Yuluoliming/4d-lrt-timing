"""Phase 1: everything measured on one readout window (overlay signal event or ttbar_pu200 reference event).

1. hit arrays of the window (offset4d.window), dense layer index, module key, first-pass flag;
2. per scenario of group A (measured positions) and group B (long strips at the true along-strip position): measured
   time, its sigma and the hits kept (offset4d.timing.measured_time_crn: common random numbers per event, static
   module effects); KEEP words per scenario-pipeline (offset4d.scenarios_p1.Layout);
3. offset4d.triplets.pair_kernel on every edge pair (B, C) of the calibrated map: per bit (scenario, pipeline,
   acceptance) the inner / outer doublets, triplets, supported edges (any A) and supported edges (primary A);
4. signal windows: true seeds of the H -> ss daughters (generator final-state charged particles with a PDG 36
   ancestor): first in-window hit per layer, consecutive layers, triples in the map -> offset4d.triplets.seed_masks;
   and the true-time residuals of their consecutive hit pairs with chord and origin-referenced distances.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .constants import C_MM_PER_NS, LONG_STRIP
from .layers import N_LAYERS, consecutive_triples, first_hits_by_layer
from .scenarios_p1 import GROUP_A, GROUP_B, Layout
from .strips import along_dir, sigma_along
from .timing import crn_draws, measured_time_crn
from .triplets import N_SEC, pair_kernel, sector_layout, seed_masks
from .truth import helix_params

LAYOUT_A = Layout(GROUP_A)
LAYOUT_B = Layout(GROUP_B)


class MapCal:
    """The calibrated layer-triple map (outputs/phase1/calibration/map_cal.npz)."""

    def __init__(self, path):
        z = np.load(path)
        self.triples = [tuple(int(v) for v in t) for t in z["triples"]]
        self.CAL = z["CAL"].astype(np.float64)
        self.DPHIOUT = z["DPHIOUT"].astype(np.float64)
        self.DZOUT = z["DZOUT"].astype(np.float64)
        self.pairs = [tuple(int(v) for v in p) for p in z["pairs"]]
        self.tidx = {t: i for i, t in enumerate(self.triples)}
        self.pair_rows = {}
        for (b, c) in self.pairs:
            rows = [i for i, t in enumerate(self.triples) if (t[1], t[2]) == (b, c)]
            self.pair_rows[(b, c)] = rows


def _X(det, x, y, z, true_along):
    ux, uy, uz = along_dir(det, x, y)
    return np.ascontiguousarray(np.stack([x, y, z, np.arctan2(y, x), ux, uy, uz, sigma_along(det, true_along)], 1))


def scenario_arrays(lay: Layout, w, x, y, z, event_key):
    n = len(x)
    det = w["det"].astype(np.int64)
    draws = crn_draws(n, event_key)
    T = np.empty((n, lay.NS)); SG = np.empty((n, lay.NS)); keeps = []
    for s, sc in enumerate(lay.sc):
        t, sg, kp = measured_time_crn(sc, w["t_window"], det, w["mod"], x, y, z, draws)
        T[:, s] = t; SG[:, s] = sg; keeps.append(kp)
    KEEP = lay.keep_words(keeps, ~w["used"].astype(bool))
    return T, SG, KEEP


def run_group(lay: Layout, X, T, SG, KEEP, lid, mc: MapCal, n_chunks: int):
    """Kernel on every pair. Returns counts (P, 5, 64 W) and seconds per pair."""
    order = np.argsort(lid, kind="stable")
    st = np.searchsorted(lid[order], np.arange(N_LAYERS + 1))
    of_layer = [order[st[k]:st[k + 1]] for k in range(N_LAYERS)]
    sect = {}
    out = np.zeros((len(mc.pairs), 5, 64 * lay.W), np.int64)
    secs = np.zeros(len(mc.pairs))
    for ip, (b, c) in enumerate(mc.pairs):
        rows = mc.pair_rows[(b, c)]
        mids = of_layer[b]; outer = of_layer[c]
        if len(mids) == 0 or len(outer) == 0:
            continue
        inn = np.concatenate([of_layer[mc.triples[r][0]] for r in rows])
        inn_k = np.concatenate([np.full(len(of_layer[mc.triples[r][0]]), j, np.int64) for j, r in enumerate(rows)])
        if len(inn) == 0:
            continue
        io, ist = sector_layout(X[inn, 3])
        if c not in sect:
            sect[c] = sector_layout(X[outer, 3])
        oo, ost = sect[c]
        t0 = time.perf_counter()
        r = pair_kernel(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, mids, inn, inn_k, io, ist, outer, oo, ost,
                        N_SEC, float(mc.DPHIOUT[rows[0]]), float(mc.DZOUT[rows[0]]), mc.CAL[rows], n_chunks)
        secs[ip] = time.perf_counter() - t0
        out[ip] = r.sum(0)
    return out, secs


SPECIES = {211: 0, 321: 1, 2212: 2, 11: 3, 13: 3}   # pi, K, p, e/mu; everything else 4


def daughters(p):
    """H -> ss daughters among the particles of a signal event, with truth kinematics."""
    sel = (p["gen_status"] == 1) & p["from36"].astype(bool) & (np.abs(p["charge"]) > 0.5)
    hx = helix_params(p["vx"], p["vy"], p["vz"], p["px"], p["py"], p["pz"], p["charge"])
    ap = np.abs(p["pdg_id"]).astype(np.int64)
    sp = np.array([SPECIES.get(int(a), 4) for a in ap], np.int64)
    pmag = np.sqrt(p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2)
    return sel, {"pid": p["particle_id"].astype(np.int64), "pdg": p["pdg_id"].astype(np.int64), "q": p["charge"],
                 "pt": hx["pt"], "p": pmag, "eta": hx["eta"], "d0": hx["d0"], "abs_d0": hx["abs_d0"], "z0": hx["z0"],
                 "r_prod": hx["r_prod"], "vz": p["vz"], "species": sp}


def signal_truth(w, p, mc: MapCal, X_A, X_B, lay_A, arrays_A, lay_B, arrays_B):
    sel, kin = daughters(p)
    dpid = kin["pid"][sel]
    own = w["owner"] == 0
    is_d = own & np.isin(w["pid"], dpid)
    lid = w["lid"].astype(np.int64)
    ps, ls, hs, ts = first_hits_by_layer(w["pid"], lid, w["t_window"], is_d)
    tr = consecutive_triples(ps, ls, hs)
    inmap = np.array([tuple(t) in mc.tidx for t in tr[:, :3]], bool) if len(tr) else np.zeros(0, bool)
    seeds = tr[inmap]
    k = np.array([mc.tidx[tuple(t)] for t in seeds[:, :3]], np.int64) if len(seeds) else np.zeros(0, np.int64)
    drow = {int(v): i for i, v in enumerate(dpid)}          # particle id -> row among the daughters
    prow = np.array([drow[int(w["pid"][a])] for a in seeds[:, 3]], np.int64)
    out = {"seed_triple": k, "seed_prow": prow, "seed_hits": seeds[:, 3:6] if len(seeds) else np.zeros((0, 3), np.int64)}
    for tag, lay, X, (T, SG, KEEP) in (("A", lay_A, X_A, arrays_A), ("B", lay_B, X_B, arrays_B)):
        if len(seeds):
            out[f"seed_mask{tag}"] = seed_masks(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, seeds[:, 3].copy(),
                                                seeds[:, 4].copy(), seeds[:, 5].copy(), k, mc.CAL, mc.DPHIOUT, mc.DZOUT)
        else:
            out[f"seed_mask{tag}"] = np.zeros((0, lay.W), np.uint64)
    # all consecutive true pairs of the daughters (TOF bias study): true times, measured and true positions
    same = ps[:-1] == ps[1:]
    a, b = hs[:-1][same], hs[1:][same]
    xm = np.stack([w["x"], w["y"], w["z"]], 1).astype(np.float64)
    xt = np.stack([w["tx"], w["ty"], w["tz"]], 1).astype(np.float64)
    dt = w["t_window"][b] - w["t_window"][a]
    for tag, P in (("meas", xm), ("true", xt)):
        d = np.linalg.norm(P[b] - P[a], axis=1)
        out[f"pair_rc_{tag}"] = dt - d / C_MM_PER_NS
        out[f"pair_ro_{tag}"] = dt - (np.linalg.norm(P[b], axis=1) - np.linalg.norm(P[a], axis=1)) / C_MM_PER_NS
        out[f"pair_d_{tag}"] = d
    out["pair_layers"] = np.stack([lid[a], lid[b]], 1)
    out["pair_prow"] = np.array([drow[int(v)] for v in w["pid"][a]], np.int64)
    # per daughter: kinematics and the number of layers it has in the window
    nl = np.zeros(int(sel.sum()), np.int64)
    if len(ps):
        u, cnt = np.unique(ps, return_counts=True)
        for v, cc in zip(u, cnt):
            nl[drow[int(v)]] = cc
    for key, v in kin.items():
        out[f"d_{key}"] = np.asarray(v)[sel]
    out["d_nlayers"] = nl
    return out


def process(w: dict, mc: MapCal, event_key: int, n_chunks: int, particles: dict | None = None) -> dict:
    t0 = time.perf_counter()
    det = w["det"].astype(np.int64)
    lid = w["lid"].astype(np.int64)
    x, y, z = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    long_ = np.isin(det, LONG_STRIP)
    xb = np.where(long_, w["tx"], x).astype(np.float64)
    yb = np.where(long_, w["ty"], y).astype(np.float64)
    zb = np.where(long_, w["tz"], z).astype(np.float64)
    X_A = _X(det, x, y, z, False)
    X_B = _X(det, xb, yb, zb, True)
    arrA = scenario_arrays(LAYOUT_A, w, x, y, z, event_key)
    arrB = scenario_arrays(LAYOUT_B, w, xb, yb, zb, event_key)
    t1 = time.perf_counter()
    cA, sA = run_group(LAYOUT_A, X_A, *arrA, lid, mc, n_chunks)
    t2 = time.perf_counter()
    cB, sB = run_group(LAYOUT_B, X_B, *arrB, lid, mc, n_chunks)
    t3 = time.perf_counter()
    res = {"countsA": cA, "countsB": cB, "secsA": sA, "secsB": sB,
           "n_hits": len(x), "n_oot": int(w["oot"].sum()), "owner_counts": np.bincount(w["owner"], minlength=4),
           "used_frac": float(w["used"].mean()),
           "keepA_frac": np.array([[np.mean((arrA[2][:, (2 * i + 1) // 64] >> np.uint64((2 * i + 1) % 64)) & np.uint64(1))
                                     for i in range(LAYOUT_A.NSP)]]),
           "t_prep": t1 - t0, "t_groupA": t2 - t1, "t_groupB": t3 - t2}
    if particles is not None:
        res.update(signal_truth(w, particles, mc, X_A, X_B, LAYOUT_A, arrA, LAYOUT_B, arrB))
    res["t_total"] = time.perf_counter() - t0
    return res
