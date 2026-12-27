"""P2.1 prototype (5 tuning events; the mandatory STOP before any 100-window production).

Per (window, scenario), single host, fixed threads, every stage timed:
  space points (offset4d.spacepoints) -> per-hit CRN times combined per space point -> triplet emission (offset4d.chain.emit:
  the Phase 1 kernel's own tests) -> per (pipeline, acceptance): CA candidates (>= MIN_HITS hits) -> fit-free ambiguity
  resolution (hits desc, curvature consistency asc; MAX_SHARED shared hits) -> closed-form helix fit of the kept
  candidates (offset4d.fit) -> truth matching (majority particle, purity = fraction of its hits on the candidate's
  majority particle; a particle is identified by (sub-event part, particle id)).
Samples:
  signal  overlay windows g (production windows); denominator: the prereg signal particles (H -> ss daughters,
          pT > 1 GeV, r_prod <= 260 mm, >= 5 layers in the window).
  ttbar   single ttbar_pu200 events j as released (no window, hits shuffled), prompt acceptance, full pipeline; the
          ACTS CKF yardstick = the released `tracks` of the same events on the same hits (hit_ids are file-order indices
          of the event's hits).  Denominator: charged, pT > 1 GeV, |d0| < 3 mm, >= 5 layers.
Memory: process RSS after each stage and the Windows peak working set.
Output: outputs/phase2/prototype/p21_<sample>_<name>_<scenario>.json
Usage: python -I scripts/phase2/p21_prototype.py signal|ttbar FIRST LAST SCEN[,SCEN...] [MIN_HITS]
       SCEN in S0, S3b, S4, S5_center, S5 (true along-strip position), S0_true_along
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

from offset4d.chain import MAX_SHARED, candidates, emit, resolve  # noqa: E402
from offset4d.constants import DET_IS_BARREL, LONG_STRIP, SIGMA_ALONG, SIGMA_RPHI  # noqa: E402
from offset4d.fit import fit_all  # noqa: E402
from offset4d.io import DEFAULT_SEED, event_permutation  # noqa: E402
from offset4d.p1event import MapCal, daughters  # noqa: E402
from offset4d.scenarios_p1 import Layout  # noqa: E402
from offset4d.spacepoints import SP_SIGMA_ALONG, build, combine_times, load_default  # noqa: E402
from offset4d.strips import along_dir, sigma_along  # noqa: E402
from offset4d.timing import crn_draws, measured_time_crn  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store, overlay_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "12"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
D1 = ROOT / "data/phase1"
OUT = ROOT / "outputs/phase2/prototype"
OUT.mkdir(parents=True, exist_ok=True)
MC2 = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
GEO = load_default(ROOT)
SP_SIGMA_RPHI = 0.73        # outputs/phase2/calibration/ec_ls_sp_validation.json
PROC = psutil.Process()
PUR = (0.5, 0.75)
DUMP = os.environ.get("P21_DUMP", "")   # non-empty: per-candidate diagnostics to OUT/diag/<DUMP>_<scen>_<run>.npz


def mem():
    mi = PROC.memory_info()
    return {"rss_gb": mi.rss / 2**30, "peak_gb": getattr(mi, "peak_wset", mi.rss) / 2**30}


@nb.njit(cache=True)
def _path_quality(hits, start, X):
    """Per candidate: rms of the differences of consecutive three-point curvatures (fit-free consistency)."""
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


def truth_match(hits, start, key):
    """Majority particle key and purity of each candidate (key < 0: no particle)."""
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
    cnt = np.where(gk < 0, 0, cnt)                     # hits of no particle never make a majority
    o2 = np.lexsort((-cnt, gc))
    first = np.r_[True, gc[o2][1:] != gc[o2][:-1]]
    maj = np.full(nc, -1, np.int64); best = np.zeros(nc)
    maj[gc[o2][first]] = gk[o2][first]; best[gc[o2][first]] = cnt[o2][first]
    return maj, best / np.diff(start)


def metrics(maj, pur, reco_pt, reco_d0, denom_keys, sel=None):
    """Efficiency / fake / duplicate rates at each purity threshold for the candidates in sel."""
    sel = np.ones(len(maj), bool) if sel is None else sel
    out = {"n_candidates": int(sel.sum())}
    for thr in PUR:
        good = sel & (pur >= thr) & (maj >= 0)
        matched = np.unique(maj[good])
        found = np.isin(denom_keys, matched)
        n_good_d = int(np.isin(maj[good], denom_keys).sum())
        n_part_d = int(found.sum())
        out[f"pur{int(thr * 100)}"] = {
            "efficiency": float(found.mean()) if len(denom_keys) else float("nan"), "found": n_part_d,
            "denominator": int(len(denom_keys)),
            "fake_rate": float(1.0 - good.sum() / max(sel.sum(), 1)),
            "duplicate_rate": float((good.sum() - len(matched)) / max(good.sum(), 1)),
            "duplicate_rate_denominator_particles": float((n_good_d - n_part_d) / max(n_good_d, 1))}
    return out, None


def hit_keys(w):
    pid = w["pid"].astype(np.int64)
    src = w["src"].astype(np.int64) if "src" in w else np.zeros(len(pid), np.int64)
    return np.where(pid > 0, (src << 40) | pid, -1)


def n_layers(keys, lid, denom):
    m = np.isin(keys, denom)
    k = keys[m] * 64 + lid[m].astype(np.int64)
    u = np.unique(k) // 64
    v, c = np.unique(u, return_counts=True)
    out = np.zeros(len(denom), np.int64)
    pos = np.searchsorted(denom, v)
    out[pos] = c
    return out


def per_hit(lay, w, x, y, z, event_key):
    n = len(x)
    det = w["det"].astype(np.int64)
    draws = crn_draws(n, event_key)
    T = np.empty((n, lay.NS)); SG = np.empty((n, lay.NS)); K = np.empty((n, lay.NS), bool)
    for s, sc in enumerate(lay.sc):
        T[:, s], SG[:, s], K[:, s] = measured_time_crn(sc, w["t_window"], det, w["mod"], x, y, z, draws)
    return T, SG, K


def run(w, event_key, scen, pipes_accs, min_hits, denom, extra=None):
    """One window, one scenario.  denom: sorted particle keys of the efficiency denominator."""
    base = {"S0_true_along": "S0", "S5": "S5"}.get(scen, scen)
    true_pos = scen in ("S5", "S0_true_along")
    lay = Layout([base])
    tm = {}; mm = {}
    t0 = time.perf_counter()
    det0 = w["det"].astype(np.int64)
    x0, y0, z0 = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    if true_pos:
        lg0 = np.isin(det0, LONG_STRIP)
        x0, y0, z0 = (np.where(lg0, w[t], v).astype(np.float64) for t, v in (("tx", x0), ("ty", y0), ("tz", z0)))
    T, SG, K = per_hit(lay, w, x0, y0, z0, event_key)
    w2, info = build(w, GEO)
    det = w2["det"].astype(np.int64); lid = w2["lid"].astype(np.int64)
    x, y, z = (w2[c].astype(np.float64) for c in ("x", "y", "z"))
    if true_pos:
        lg = np.isin(det, LONG_STRIP)
        x, y, z = (np.where(lg, w2[t], v).astype(np.float64) for t, v in (("tx", x), ("ty", y), ("tz", z)))
    ux, uy, uz = along_dir(det, x, y)
    sal = np.where(w2["is_sp"], 0.0 if true_pos else SP_SIGMA_ALONG, sigma_along(det, true_pos))
    X = np.ascontiguousarray(np.stack([x, y, z, np.arctan2(y, x), ux, uy, uz, sal], 1))
    T2, SG2, K2 = combine_times(T, SG, K, w2)
    KEEP = lay.keep_words([K2[:, 0]], ~w2["used"].astype(bool))
    s_rphi = np.where(w2["is_sp"], SP_SIGMA_RPHI, SIGMA_RPHI[det])
    s_al = np.where(w2["is_sp"], SP_SIGMA_ALONG, SIGMA_ALONG[det])
    if true_pos:
        s_al = np.where(np.isin(det, LONG_STRIP), SIGMA_ALONG[1], s_al)
    r = np.hypot(x, y)
    s_z = np.where(DET_IS_BARREL[det], s_al, np.maximum(s_al * np.abs(z) / np.maximum(r, 1.0), 0.05))
    keys = hit_keys(w2)
    tm["prep"] = time.perf_counter() - t0; mm["prep"] = mem()
    t1 = time.perf_counter()
    a, m, c, ip, bits, per_pair = emit(lay, X, np.ascontiguousarray(T2), np.ascontiguousarray(SG2), KEEP, lid, MC2, NCH)
    tm["emit"] = time.perf_counter() - t1; mm["emit"] = mem()
    res = {"scenario": scen, "n_rows": int(len(x)), "n_sp": info["n_sp"], "n_triplets_any_bit": int(len(a)),
           "per_bit_triplets": {f"{p}-{acc}": int(np.count_nonzero(bits & np.uint8(1 << lay.bit(base, p, acc))))
                                for p in ("full", "residual") for acc in ("prompt", "LRT")},
           "emitted_bytes_gb": float((a.nbytes + m.nbytes + c.nbytes + ip.nbytes + bits.nbytes) / 2**30), "runs": {}}
    nl = n_layers(keys, w2["lid"], denom) if len(denom) else np.zeros(0, np.int64)
    for pipe, acc in pipes_accs:
        b = lay.bit(base, pipe, acc)
        sel = (bits & np.uint8(1 << b)) != 0
        t2 = time.perf_counter()
        hits, start, ginfo = candidates(a[sel], m[sel], c[sel], X, min_hits)
        t3 = time.perf_counter(); m3 = mem()
        nh = np.diff(start)
        qcurv = _path_quality(hits, start, X)
        quality = -nh.astype(np.float64) * 1e3 + np.minimum(qcurv * 1e3, 999.0)
        keep = resolve(hits, start, quality, len(x), MAX_SHARED)
        t4 = time.perf_counter()
        kept = np.where(keep)[0]
        kstart = np.r_[0, np.cumsum(nh[kept])]
        khits = np.concatenate([hits[start[i]:start[i + 1]] for i in kept]) if len(kept) else np.zeros(0, np.int64)
        fits = fit_all(khits, kstart, X, s_rphi, s_z)
        t5 = time.perf_counter()
        maj, pur = truth_match(khits, kstart, keys)
        knh = np.diff(kstart)
        ndf = np.maximum(2 * knh - 5, 1)
        chi2n = (fits[:, 6] + fits[:, 7]) / ndf
        reco_pt = fits[:, 0]; reco_d0 = np.abs(fits[:, 1])
        if DUMP:
            (OUT / "diag").mkdir(exist_ok=True)
            np.savez_compressed(OUT / "diag" / f"{DUMP}_{scen}_{pipe}-{acc}.npz", nh=knh, chi2xy=fits[:, 6], chi2z=fits[:, 7],
                                pt=fits[:, 0], d0=fits[:, 1], pur=pur, maj=maj, in_den=np.isin(maj, denom), hits=khits, start=kstart,
                                X=X, s_rphi=s_rphi, s_z=s_z, keys=keys)
        run_r = {"candidates_before_ambiguity": int(len(nh)), "kept": int(len(kept)), "graph": ginfo,
                 "time_s": {"ca": t3 - t2, "ambiguity": t4 - t3, "fit": t5 - t4}, "mem_after_ca": m3,
                 "fit_failed": int(np.count_nonzero(~np.isfinite(reco_pt)))}
        base_sel = np.isfinite(reco_pt)
        run_r["all"], _ = metrics(maj, pur, reco_pt, reco_d0, denom, base_sel)
        # frontier: chi2/ndf cut x minimum hits
        fr = []
        for mh in (min_hits, min_hits + 1, min_hits + 2, min_hits + 3):
            for cut in (2.0, 5.0, 10.0, 30.0, 100.0, np.inf):
                s_ = base_sel & (knh >= mh) & (chi2n < cut)
                mt, _ = metrics(maj, pur, reco_pt, reco_d0, denom, s_)
                fr.append({"min_hits": mh, "chi2ndf_max": float(cut), **mt})
        run_r["frontier"] = fr
        if extra is not None:
            run_r.update(extra(maj, pur, fits, knh, denom, nl, base_sel))
        if len(denom):
            run_r["denominator_ge5_layers"] = int(np.count_nonzero(nl >= 5))
        res["runs"][f"{pipe}-{acc}"] = run_r
        del hits, start
    res["time_s"] = tm; res["mem"] = mm; res["mem_end"] = mem()
    return res, (w2, keys, nl)


def signal_main(first, last, scens, min_hits):
    sys.path.insert(0, str(ROOT / "scripts/phase1"))
    from p1_controls import Signal  # noqa: E402
    sig = Signal()
    pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    man = dict(np.load(D1 / "overlay_manifest.npz"))
    for g in range(first, last + 1):
        w = overlay_window(g, sig, pu, man, 500)
        p, eid = sig.particles(g)
        sel, kin = daughters(p)
        ok = sel & (kin["pt"] > 1.0) & (kin["r_prod"] <= 260.0)
        d_keys_all = np.sort(kin["pid"][ok].astype(np.int64))         # signal part: src 0
        keys0 = hit_keys(w)
        nl = n_layers(keys0, w["lid"], d_keys_all)
        denom = d_keys_all[nl >= 5]
        info_p = {int(k): (float(kin["abs_d0"][ok][i]), float(kin["r_prod"][ok][i]), float(kin["pt"][ok][i]), int(kin["species"][ok][i]))
                  for i, k in enumerate(kin["pid"][ok].astype(np.int64)) if k in set(denom.tolist())}

        def extra(maj, pur, fits, knh, den, nl_, base_sel):
            # efficiency per truth bin (|d0|, r_prod, pT, species) at purity >= 0.5 / 0.75
            out = {}
            for thr in PUR:
                found = set(maj[base_sel & (pur >= thr)].tolist())
                rows = [(info_p[k][0], info_p[k][1], info_p[k][2], info_p[k][3], k in found) for k in den.tolist()]
                out[f"particles_pur{int(thr * 100)}"] = rows
            fk = base_sel & (pur < 0.5)
            out["fakes_reco_absd0_pt"] = np.stack([np.abs(fits[fk, 1]), fits[fk, 0]], 1).round(3).tolist()[:20000]
            return out

        for scen in scens:
            res, _ = run(w, g, scen, [("residual", "LRT"), ("full", "LRT")], min_hits, denom, extra)
            res.update({"sample": "signal", "g": g, "event_id": eid, "n_denominator": int(len(denom)), "threads": NTH})
            (OUT / f"p21_signal_g{g:03d}_{scen}.json").write_text(json.dumps(res))
            r = res["runs"]
            print(f"sig {g} {scen:13s}: triplets {res['per_bit_triplets']}, emit {res['time_s']['emit']:.1f} s, "
                  f"peak {res['mem_end']['peak_gb']:.1f} GB | " + " | ".join(
                      f"{k}: kept {v['kept']} eff50 {v['all']['pur50']['efficiency']:.3f} fake50 {v['all']['pur50']['fake_rate']:.3f} "
                      f"ca {v['time_s']['ca']:.1f}s" for k, v in r.items()), flush=True)


def ttbar_main(first, last, scens, min_hits):
    import pyarrow.parquet as pq
    D = D1 / "ttbar_pu200_n100/compact"
    tt = Store(D / "hits", salt=0x77)
    P = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
    Poff = np.load(D / "particles/off.npy")
    tracks = pq.read_table(D1 / "ttbar_pu200_n100/tracks/train-00000-of-01000.parquet").to_pylist()
    tr_by_eid = {int(t["event_id"]): t for t in tracks}
    for j in range(first, last + 1):
        h = tt.row(j)
        h["t_window"] = h["t"].astype(np.float64)
        h["owner"] = np.zeros(len(h["t"]), np.int8); h["oot"] = np.zeros(len(h["t"]), bool)
        h["src"] = np.zeros(len(h["t"]), np.int32)
        s, e = Poff[j], Poff[j + 1]
        hx = helix_params(*(P[cc][s:e] for cc in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
        good = (np.abs(P["charge"][s:e]) > 0.5) & (hx["pt"] > 1.0) & (hx["abs_d0"] < 3.0)
        cand = np.sort(P["particle_id"][s:e][good].astype(np.int64))
        keys0 = hit_keys(h)
        denom = cand[n_layers(keys0, h["lid"], cand) >= 5]
        # ACTS CKF yardstick on the same event and hits
        eid = int(tt.event_id[j])
        n = len(h["t"])
        perm = event_permutation(n, (0x77 << 32) + eid, DEFAULT_SEED)
        inv = np.empty(n, np.int64); inv[perm] = np.arange(n)
        t = tr_by_eid[eid]
        th = [inv[np.asarray(x, np.int64)] for x in t["hit_ids"]]
        st = np.r_[0, np.cumsum([len(x) for x in th])]
        ah = np.concatenate(th)
        maj, pur = truth_match(ah, st, keys0)
        qop = np.asarray(t["qop"], np.float64); theta = np.asarray(t["theta"], np.float64)
        apt = np.sin(theta) / np.abs(qop); ad0 = np.abs(np.asarray(t["d0"], np.float64))
        acts = {}
        for nm, sel in (("all", np.ones(len(apt), bool)), ("pt_gt1_absd0_lt3", (apt > 1.0) & (ad0 < 3.0))):
            acts[nm], _ = metrics(maj, pur, apt, ad0, denom, sel)
        acts["n_tracks"] = len(apt)
        assert np.array_equal(np.unique(ah), np.where(h["used"])[0])          # used = hits on the released tracks
        for scen in scens:
            def extra(maj_, pur_, fits, knh, den, nl_, base_sel):
                sel = base_sel & (fits[:, 0] > 1.0) & (np.abs(fits[:, 1]) < 3.0)
                mt, _ = metrics(maj_, pur_, fits[:, 0], np.abs(fits[:, 1]), den, sel)
                return {"pt_gt1_absd0_lt3": mt}
            res, _ = run(h, 100000 + j, scen, [("full", "prompt")], min_hits, denom, extra)
            res.update({"sample": "ttbar_event", "j": j, "event_id": eid, "n_denominator": int(len(denom)),
                        "acts_ckf": acts, "threads": NTH})
            (OUT / f"p21_ttbar_j{j:03d}_{scen}.json").write_text(json.dumps(res))
            r = res["runs"]["full-prompt"]
            print(f"tt {j} {scen}: ours eff50 {r['all']['pur50']['efficiency']:.3f} fake50 {r['all']['pur50']['fake_rate']:.3f} "
                  f"dup {r['all']['pur50']['duplicate_rate']:.3f} kept {r['kept']} | ACTS eff50 {acts['all']['pur50']['efficiency']:.3f} "
                  f"fake50 {acts['all']['pur50']['fake_rate']:.3f} dup {acts['all']['pur50']['duplicate_rate']:.3f} n {acts['n_tracks']} "
                  f"| emit {res['time_s']['emit']:.1f} s ca {r['time_s']['ca']:.1f} s peak {res['mem_end']['peak_gb']:.1f} GB", flush=True)


if __name__ == "__main__":
    sample, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    scens = sys.argv[4].split(",")
    mh = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    (signal_main if sample == "signal" else ttbar_main)(a, b, scens, mh)
