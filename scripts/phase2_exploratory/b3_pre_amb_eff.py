"""POST-FREEZE EXPLORATORY (list B3): signal efficiency before and after the greedy ambiguity resolution, on tuning windows
g = 0-19 (never the test set), full-LRT, for S0, S0_gate, S3b, S4, S5.

The frozen functions are called in the frozen order (offset4d.p2run: prepare, emit_triplets, select_bit, chain_candidates,
chain_finish); the wrapper only looks at the CA candidates between chain_candidates and chain_finish.
Per denominator particle (>= 5 layers) it stores
  pre_*    any CA candidate before the ambiguity resolution with purity >= 0.5 (0.75), and with purity >= 0.5 that passes a
           selection after the frozen fit + outlier step applied to that candidate alone
  post_*   the same for the kept candidates (the frozen result)
Only candidates with >= 3 hits of one denominator particle can reach purity 0.5 with >= 5 hits, so only those are fitted.
Output: outputs/phase2_exploratory/b3_pre_ambiguity/windows/gNNN_<control>.npz    Summary: b3_summary.py
Usage: python -I b3_pre_amb_eff.py FIRST LAST CONTROL[,CONTROL...]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/phase2")]
import numpy as np  # noqa: E402

import p23_produce as P  # noqa: E402
from offset4d.fit import fit_all_clean  # noqa: E402

R = P.R
OUT = ROOT / "outputs/phase2_exploratory/b3_pre_ambiguity/windows"
SEL = {"all": None, "WP1": (7, 10.0), "WP2": (7, 2.0), "p8_5": (8, 5.0), "p8_10": (8, 10.0), "p6_10": (6, 10.0)}


def flags(keys, nh, chi2, maj, pur):
    out = {}
    ok = np.isfinite(chi2) & (maj >= 0)
    for n, c in SEL.items():
        s = ok if c is None else ok & (nh >= c[0]) & (chi2 < c[1])
        out[n] = np.isin(keys, maj[s & (pur >= 0.5)])
    out["all75"] = np.isin(keys, maj[ok & (pur >= 0.75)])
    return out


def pre_ambiguity(q, hits, start, keys, cfg):
    """Fit + match of the candidates that can match a denominator particle, each taken alone."""
    nc = len(start) - 1
    k = q["keys"]
    row = np.full(len(k), -1, np.int64)
    p = np.clip(np.searchsorted(keys, k), 0, len(keys) - 1)
    on = keys[p] == k
    row[on] = p[on]
    hr = row[hits]
    i = np.where(hr >= 0)[0]
    cid = np.searchsorted(start, i, "right") - 1
    u, c = np.unique(cid * len(keys) + hr[i], return_counts=True)
    cand = np.unique(u[c >= 3] // len(keys))
    nh = np.diff(start)[cand]
    s2 = np.r_[0, np.cumsum(nh)].astype(np.int64)
    idx = np.repeat(start[cand], nh) + (np.arange(s2[-1]) - np.repeat(s2[:-1], nh))
    h2 = hits[idx]
    raw_maj, raw_pur = R.truth_match(h2, s2, k)
    f, hk = fit_all_clean(h2, s2, q["X"], q["s_rphi"], q["s_z"], cfg["outlier_chi2"], cfg["outlier_max_drop"], cfg["outlier_min_keep"])
    cc = np.repeat(np.arange(len(cand)), nh)[hk]
    n3 = np.bincount(cc, minlength=len(cand)); s3 = np.r_[0, np.cumsum(n3)].astype(np.int64)
    maj, pur = R.truth_match(h2[hk], s3, k)
    chi2 = (f[:, 6] + f[:, 7]) / np.maximum(2 * n3 - 5, 1)
    fl = flags(keys, n3, chi2, maj, pur)
    fl["raw"] = np.isin(keys, raw_maj[(raw_pur >= 0.5) & (raw_maj >= 0)])
    return fl, nc, len(cand)


def main():
    first, last, ctls = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(",")
    assert 0 <= first <= last <= 49, "tuning windows only"
    P.check_freeze("test")            # hash check of the frozen code; no test window is opened here
    cfg = dict(R.CHAIN)
    geo = P.load_default(ROOT); mc = P.MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    sig = R.SignalSample(P.D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
    man = dict(np.load(P.D1 / "overlay_manifest.npz"))
    OUT.mkdir(parents=True, exist_ok=True)
    for g in range(first, last + 1):
        todo = [c for c in ctls if not (OUT / f"g{g:03d}_{c}.npz").exists()]
        if not todo:
            continue
        w = P.overlay_window(g, sig, pu, man, 500)
        tr = P.signal_truth(w, sig.particles(g)[0])
        m = tr["n_layers"] >= 5
        keys = tr["keys"][m]
        for c in todo:
            t0 = time.perf_counter()
            q = R.prepare(w, R.control(c), g, geo)
            (a, mm, cc, ip, bits, _), _ = R.emit_triplets(q, mc, P.NCH)
            del ip
            aa, m2, c2 = R.select_bit(q, a, mm, cc, bits, "full", "LRT")
            del a, mm, cc, bits
            hits, start, msc, gi, _ = R.chain_candidates(q, aa, m2, c2, cfg)
            nt = len(aa)
            del aa, m2, c2
            pre, nc, nf = pre_ambiguity(q, hits, start, keys, cfg)
            r = R.chain_finish(q, hits, start, msc, cfg)
            chi = np.where(np.isfinite(r["fits"][:, 0]), r["chi2ndf"], np.nan)
            post = flags(keys, r["nh"], chi, r["maj"], r["pur"])
            meta = {"g": g, "control": c, "n_triplets": int(nt), "n_candidates": nc, "n_candidates_near_signal": int(nf),
                    "n_kept": r["n_kept"], "seconds": time.perf_counter() - t0}
            P.save_npz(OUT / f"g{g:03d}_{c}.npz", meta=np.array(json.dumps(meta)), keys=keys, abs_d0=tr["abs_d0"][m], eta=tr["eta"][m],
                       **{f"pre_{k}": v for k, v in pre.items()}, **{f"post_{k}": v for k, v in post.items()})
            print(f"g{g:03d} {c:8s} den {len(keys):3d}  cand {nc:9d}  pre {int(pre['all'].sum()):3d}  post {int(post['all'].sum()):3d}  "
                  f"WP2 {int(pre['WP2'].sum()):3d} -> {int(post['WP2'].sum()):3d}  {meta['seconds']:.0f} s  peak {P.peak_gb():.1f} GB", flush=True)
            del q, hits, start, msc, r


if __name__ == "__main__":
    main()
