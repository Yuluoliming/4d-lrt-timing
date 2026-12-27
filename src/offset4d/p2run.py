"""Phase 2: one window (or one ttbar event) under one control, end to end.

A control (offset4d.controls.Control) is a Phase 1 time model plus what the reconstruction does with the measured
times (pair-test sigma, per-hit gate, recalibration, tail flag).  For one control and one window:

  prepare   per-hit CRN times (controls.measure, the Phase 1 random numbers), endcap long-strip space points
            (offset4d.spacepoints; times averaged per space point), positions, per-hit sigmas, truth keys
  emit      the Phase 1 kernel's triplets of the control (offset4d.chain.emit, one control = 4 bits)
  chain     per (pipeline, acceptance): CA graph -> candidates (CHAIN["grow"]) -> fit-free ambiguity resolution
            -> closed-form helix fit with outlier-hit rejection -> truth matching

CHAIN holds the chainer settings; they are tuned on S0 on the tuning set only and frozen in
configs/prereg_phase2_v1.json.  No test-set window is processed before that freeze (scripts check the freeze file).
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numba as nb
import numpy as np

from .chain import MAX_ITER, build_graph, candidates, candidates_v2, emit, resolve, resolve_trim
from .constants import DET_IS_BARREL, LONG_STRIP, SIGMA_ALONG, SIGMA_RPHI
from .controls import CONTROLS_A, CONTROLS_B, GATE, C, Control, ControlLayout, measure
from .fit import fit_all, fit_all_clean
from .scenarios_p1 import scenario as p1_scenario
from .spacepoints import SP_SIGMA_ALONG, build, combine_times
from .strips import along_dir, sigma_along
from .timing import SCENARIOS, crn_draws
from .window import Store

SP_SIGMA_RPHI = 0.73          # outputs/phase2/calibration/ec_ls_sp_validation.json
PUR = (0.5, 0.75)

# Chainer settings.  "v1" = the P2.1 prototype (p21_stress_test.md); the frozen values are written by the freeze.
# Frozen chainer (tuned on S0, tuning set; outputs/phase2/tuning/explore{1,3,4}_summary.md): prototype CA walk (v1),
# greedy ambiguity in (hits desc, smoothness) order with trimming of shared hits, then the fit with leave-one-out
# rejection of at most one outlier hit.  The v2 walk, fit-ordered ambiguity and max_shared = 2 were tried and dropped.
CHAIN = {"grow": "v1", "min_hits": 5, "max_iter": MAX_ITER, "max_shared": 1, "order": "hits", "ambiguity": "trim",
         "outlier_chi2": 10.0, "outlier_max_drop": 1, "outlier_min_keep": 5,
         "k_ms": 0.1, "t_ms": 2.0, "s_cut": 25.0, "w_hits": 1.0, "amb_chi2": 10.0}     # last five: unused by v1 / hits

# Phase 2 addition (slow-LLP control): the per-hit gate of S0_gate at uniform 100 ps resolution, no pair test, so that the
# +2 ns edge applies to strip hits as well (at S3b resolution the strip gate edge is +2 + 3 x 1 ns).
EXTRA = [C("G100_gate", "S4", pair=None, gate=GATE, note="per-hit gate [-1-3s, +2+3s] ns at 100 ps everywhere, no pair test")]
_BY_NAME = {c.name: c for c in CONTROLS_A + CONTROLS_B + EXTRA}


def control(name: str) -> Control:
    """Control by name: the addendum controls (offset4d.controls), the Phase 1 scenarios and S6 variants
    (offset4d.scenarios_p1), and k variants '<scenario>_k<k>' (e.g. S3b_k4.0, S4_k5.0, S5_k4.0)."""
    if name in _BY_NAME:
        return _BY_NAME[name]
    if "_k" in name and name.split("_k")[0] in SCENARIOS:
        base, k = name.split("_k")
        return Control(name, replace(SCENARIOS[base], name=name, pair_k=float(k)))
    return C(name, p1_scenario(name))


def hit_keys(w):
    pid = w["pid"].astype(np.int64)
    src = w["src"].astype(np.int64) if "src" in w else np.zeros(len(pid), np.int64)
    return np.where(pid > 0, (src << 40) | pid, -1)


def n_layers(keys, lid, denom, mask=None):
    """Number of distinct layers with hits of each denominator particle (optionally only hits in mask)."""
    m = np.isin(keys, denom)
    if mask is not None:
        m &= mask
    k = keys[m] * 64 + lid[m].astype(np.int64)
    u = np.unique(k) // 64
    v, c = np.unique(u, return_counts=True)
    out = np.zeros(len(denom), np.int64)
    out[np.searchsorted(denom, v)] = c
    return out


def truth_match(hits, start, key):
    """Majority particle key and purity of each candidate (key < 0: no particle; such hits never make a majority)."""
    nc = len(start) - 1
    if nc == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    cid = np.repeat(np.arange(nc), np.diff(start))
    k = key[hits]
    o = np.lexsort((k, cid))
    cs, ks = cid[o], k[o]
    br = np.r_[True, (cs[1:] != cs[:-1]) | (ks[1:] != ks[:-1])]
    gi = np.cumsum(br) - 1
    cnt = np.bincount(gi)
    gc = cs[br]; gk = ks[br]
    cnt = np.where(gk < 0, 0, cnt)
    o2 = np.lexsort((-cnt, gc))
    first = np.r_[True, gc[o2][1:] != gc[o2][:-1]]
    maj = np.full(nc, -1, np.int64); best = np.zeros(nc)
    maj[gc[o2][first]] = gk[o2][first]; best[gc[o2][first]] = cnt[o2][first]
    return maj, best / np.diff(start)


@nb.njit(cache=True)
def path_quality(hits, start, X):
    """Per candidate: rms of the differences of consecutive three-point curvatures (the prototype's ordering key)."""
    nc = len(start) - 1
    q = np.zeros(nc)
    for i in range(nc):
        a = start[i]; b = start[i + 1]
        prev = 0.0; s = 0.0; n = 0
        for j in range(a, b - 2):
            h0 = hits[j]; h1 = hits[j + 1]; h2 = hits[j + 2]
            ax = X[h1, 0] - X[h0, 0]; ay = X[h1, 1] - X[h0, 1]; bx = X[h2, 0] - X[h1, 0]; by = X[h2, 1] - X[h1, 1]
            la = np.hypot(ax, ay); lb = np.hypot(bx, by); lc = np.hypot(X[h2, 0] - X[h0, 0], X[h2, 1] - X[h0, 1])
            k = 0.0 if la * lb * lc < 1e-12 else 2.0 * (ax * by - ay * bx) / (la * lb * lc)
            if j > a:
                s += (k - prev) ** 2; n += 1
            prev = k
        q[i] = np.sqrt(s / max(n, 1))
    return q


def prepare(w: dict, ctl: Control, event_key: int, geo) -> dict:
    """Per-hit inputs of one window under one control (space points built, times combined)."""
    t0 = time.perf_counter()
    true_pos = bool(ctl.model.true_along)
    det0 = w["det"].astype(np.int64)
    x0, y0, z0 = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    if true_pos:
        lg0 = np.isin(det0, LONG_STRIP)
        x0, y0, z0 = (np.where(lg0, w[t], v).astype(np.float64) for t, v in (("tx", x0), ("ty", y0), ("tz", z0)))
    draws = crn_draws(len(x0), event_key)
    t, sg, kp = measure(ctl, w["t_window"], det0, w["mod"], x0, y0, z0, draws)
    w2, info = build(w, geo)
    det = w2["det"].astype(np.int64); lid = w2["lid"].astype(np.int64)
    x, y, z = (w2[c].astype(np.float64) for c in ("x", "y", "z"))
    if true_pos:
        lg = np.isin(det, LONG_STRIP)
        x, y, z = (np.where(lg, w2[t_], v).astype(np.float64) for t_, v in (("tx", x), ("ty", y), ("tz", z)))
    ux, uy, uz = along_dir(det, x, y)
    sal = np.where(w2["is_sp"], 0.0 if true_pos else SP_SIGMA_ALONG, sigma_along(det, true_pos))
    X = np.ascontiguousarray(np.stack([x, y, z, np.arctan2(y, x), ux, uy, uz, sal], 1))
    T2, SG2, K2 = combine_times(t[:, None], sg[:, None], kp[:, None], w2)
    lay = ControlLayout([ctl])
    KEEP = lay.keep_words([K2[:, 0]], ~w2["used"].astype(bool))
    s_rphi = np.where(w2["is_sp"], SP_SIGMA_RPHI, SIGMA_RPHI[det])
    s_al = np.where(w2["is_sp"], SP_SIGMA_ALONG, SIGMA_ALONG[det])
    if true_pos:
        s_al = np.where(np.isin(det, LONG_STRIP), SIGMA_ALONG[1], s_al)
    r = np.hypot(x, y)
    s_z = np.where(DET_IS_BARREL[det], s_al, np.maximum(s_al * np.abs(z) / np.maximum(r, 1.0), 0.05))
    return {"ctl": ctl, "lay": lay, "X": X, "T": np.ascontiguousarray(T2), "SG": np.ascontiguousarray(SG2), "KEEP": KEEP,
            "lid": lid, "det": det, "keys": hit_keys(w2), "s_rphi": s_rphi, "s_z": s_z, "w2": w2, "n_sp": info["n_sp"],
            "n_rows": len(x), "keep_frac": float(K2[:, 0].mean()), "t_prep": time.perf_counter() - t0}


def emit_triplets(P: dict, mc, n_chunks: int):
    t0 = time.perf_counter()
    out = emit(P["lay"], P["X"], P["T"], P["SG"], P["KEEP"], P["lid"], mc, n_chunks)
    return out, time.perf_counter() - t0


def select_bit(P: dict, a, m, c, bits, pipe: str, acc: str):
    b = P["lay"].bit(P["ctl"].name, pipe, acc)
    sel = (bits & np.uint8(1 << b)) != 0
    return a[sel], m[sel], c[sel]


def chain_candidates(P: dict, aa, mm, cc, cfg: dict, G=None):
    """CA candidates of the triplets (aa, mm, cc).  Returns hits, start, mean link score, graph info, graph (v2)."""
    X = P["X"]
    if len(aa) == 0:
        return np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0), {"nodes": 0, "links": 0}, None
    if cfg["grow"] == "v1":
        hits, start, ginfo = candidates(aa, mm, cc, X, cfg["min_hits"], cfg["max_iter"])
        return hits, start, path_quality(hits, start, X), ginfo, None
    if G is None:
        G = build_graph(aa, mm, cc, cfg["max_iter"])
    ginfo = {"nodes": int(G["n_nodes"]), "links": int(len(aa)), "max_state": int(G["state"].max())}
    hits, start, msc = candidates_v2(G, aa, mm, cc, X, P["s_rphi"], P["s_z"], cfg["min_hits"], cfg["k_ms"], cfg["t_ms"],
                                     cfg["s_cut"])
    return hits, start, msc, ginfo, G


def chain_finish(P: dict, hits, start, msc, cfg: dict):
    """Ambiguity resolution, fit with outlier rejection and truth matching of the candidates."""
    tm = {}
    t1 = time.perf_counter()
    nh = np.diff(start)
    if cfg["order"] == "hits":
        quality = -nh.astype(np.float64) * 1e3 + np.minimum(msc * (1e3 if cfg["grow"] == "v1" else 1.0), 999.0)
    elif cfg["order"] == "fit":            # fit every candidate first: chi2/ndf < amb_chi2 first, then hits desc, chi2 asc
        f0 = fit_all(hits, start, P["X"], P["s_rphi"], P["s_z"])
        c2 = (f0[:, 6] + f0[:, 7]) / np.maximum(2 * nh - 5, 1)
        c2 = np.where(np.isfinite(c2), c2, 1e9)
        del f0
        quality = np.where(c2 < cfg["amb_chi2"], 0.0, 1e7) - nh.astype(np.float64) * 1e4 + np.minimum(c2, 9999.0)
    else:                                  # "score": smoothness first, hits as a bonus
        quality = msc - cfg["w_hits"] * nh
    if cfg.get("ambiguity", "reject") == "trim":
        keep, hk = resolve_trim(hits, start, quality, P["n_rows"], cfg["max_shared"], cfg["min_hits"])
    else:
        keep = resolve(hits, start, quality, P["n_rows"], cfg["max_shared"])
        hk = None
    kept = np.where(keep)[0]
    knh = nh[kept]
    kstart = np.r_[0, np.cumsum(knh)].astype(np.int64)
    idx = np.repeat(start[kept], knh) + (np.arange(int(knh.sum())) - np.repeat(kstart[:-1], knh))
    khits = hits[idx] if len(kept) else np.zeros(0, np.int64)
    if hk is not None and len(kept):
        m_ = hk[idx]
        cid = np.repeat(np.arange(len(kept)), knh)
        khits = khits[m_]
        knh = np.bincount(cid[m_], minlength=len(kept))
        kstart = np.r_[0, np.cumsum(knh)].astype(np.int64)
    tm["ambiguity"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    n_out = 0
    if cfg["outlier_max_drop"] > 0 and len(kept):
        fits, hk = fit_all_clean(khits, kstart, P["X"], P["s_rphi"], P["s_z"], cfg["outlier_chi2"],
                                 cfg["outlier_max_drop"], cfg["outlier_min_keep"])
        cid = np.repeat(np.arange(len(kept)), knh)
        n_out = int((~hk).sum())
        khits = khits[hk]
        knh = np.bincount(cid[hk], minlength=len(kept))
        kstart = np.r_[0, np.cumsum(knh)].astype(np.int64)
    else:
        fits = fit_all(khits, kstart, P["X"], P["s_rphi"], P["s_z"])
    tm["fit"] = time.perf_counter() - t2
    maj, pur = truth_match(khits, kstart, P["keys"])
    ndf = np.maximum(2 * knh - 5, 1)
    return {"n_candidates": int(len(nh)), "n_kept": int(len(kept)), "n_outlier_hits": n_out, "hits": khits,
            "start": kstart, "nh": knh, "fits": fits, "chi2ndf": (fits[:, 6] + fits[:, 7]) / ndf, "maj": maj,
            "pur": pur, "mscore": msc[kept], "time": tm}


def chain_run(P: dict, a, m, c, bits, pipe: str, acc: str, cfg: dict = None):
    """Candidates of one (pipeline, acceptance) bit, end to end, with stage times (chain = graph + candidates)."""
    cfg = dict(CHAIN, **(cfg or {}))
    aa, mm, cc = select_bit(P, a, m, c, bits, pipe, acc)
    t0 = time.perf_counter()
    hits, start, msc, ginfo, G = chain_candidates(P, aa, mm, cc, cfg)
    del G
    tc = time.perf_counter() - t0
    out = chain_finish(P, hits, start, msc, cfg)
    out["time"]["chain"] = tc
    out["graph"] = ginfo
    out["n_triplets"] = int(len(aa))
    return out


def efficiency(run: dict, denom, sel=None, thr=0.5):
    """(found mask over denom, fake rate, duplicate rate, n selected) for the kept candidates in sel."""
    s = np.isfinite(run["fits"][:, 0]) if sel is None else sel
    good = s & (run["pur"] >= thr) & (run["maj"] >= 0)
    matched = np.unique(run["maj"][good])
    found = np.isin(denom, matched)
    n = int(s.sum())
    fake = 1.0 - good.sum() / max(n, 1)
    dup = (good.sum() - len(matched)) / max(good.sum(), 1)
    return found, float(fake), float(dup), n


class SignalSample:
    """Compact signal blocks (offset4d.window stores) of one sample: hits and particles per event g."""
    PC = ["particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "gen_status", "from36"]

    def __init__(self, base: Path, n_blocks: int, salt0: int, per_block: int = 50):
        self.per = per_block
        self.h = [Store(Path(base) / f"block_{k}/hits", salt=salt0 + k) for k in range(n_blocks)]
        self.p = []
        for k in range(n_blocks):
            d = Path(base) / f"block_{k}/particles"
            cc = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in self.PC}
            self.p.append((cc, np.load(d / "off.npy"), np.load(d / "event_id.npy")))

    def __len__(self):
        return self.per * len(self.h)

    def row(self, g):
        return self.h[g // self.per].row(g % self.per)

    def particles(self, g):
        cc, off, eid = self.p[g // self.per]
        i = g % self.per
        return {n: np.asarray(v[off[i]:off[i + 1]]) for n, v in cc.items()}, int(eid[i])
