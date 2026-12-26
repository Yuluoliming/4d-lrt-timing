"""POST-FREEZE EXPLORATORY (list B1), step 1: calibration of the one constant a_ms [mm GeV] of offset4d.fit.fit_all_ms on
the tuning windows g = 0-49 only.  Truth-matched hits of the signal denominator particles (one hit per layer, in time
order) are fitted with the frozen positions and errors in the geometry of S0_true_along (every hit has a pixel-like
error there, so scattering is visible).  Two rules, in the order they were tried:
  rule 1  median chi2 probability = 0.5: gives a_ms = 0, because the frozen single-hit errors are conservative (median
          probability 0.996 already without any scattering term); it says nothing about the size of the scattering
  rule 2  (used) scattering grows as 1 / pT, so a_ms is the value at which the median chi2/ndf at 1 < pT < 2 GeV equals
          that at pT > 5 GeV
The refit (b1_refit_ms.py) is run for a scan of a_ms around this value, so no conclusion rests on the calibration.
Output: outputs/phase2_exploratory/b1_refit_ms/calibration.json      Usage: python -I b1_calibrate_ms.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OFFSET4D_THREADS"] = os.environ.get("OFFSET4D_THREADS", "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/phase2")]
import numpy as np  # noqa: E402

GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0]
CTL = ("S0", "S0_true_along")


def work(g):
    import p23_produce as P
    from offset4d.fit import fit_all_ms
    geo = P.load_default(ROOT)
    pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    sig = P.R.SignalSample(P.D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
    w = P.overlay_window(g, sig, pu, dict(np.load(P.D1 / "overlay_manifest.npz")), 500)
    tr = P.signal_truth(w, sig.particles(g)[0])
    keys = tr["keys"][tr["n_layers"] >= 5]; eta = tr["eta"][tr["n_layers"] >= 5]; pt = tr["pt"][tr["n_layers"] >= 5]
    out = []
    for c in CTL:
        q = P.R.prepare(w, P.R.control(c), g, geo)
        t = np.asarray(q["w2"]["t_window"], float)
        hits, start, kk = [], [0], []
        for i, k in enumerate(keys):
            h = np.where(q["keys"] == k)[0]
            h = h[np.argsort(t[h], kind="stable")]
            _, f = np.unique(q["lid"][h], return_index=True)
            h = h[np.sort(f)]
            if len(h) >= 5:
                hits.append(h); start.append(start[-1] + len(h)); kk.append(i)
        hits = np.concatenate(hits).astype(np.int64); start = np.array(start, np.int64)
        n = np.diff(start)
        for a in GRID:
            f = fit_all_ms(hits, start, q["X"], q["s_rphi"], q["s_z"], a)
            out.append((c, a, n, f[:, 6] + f[:, 7], eta[kk], pt[kk]))
    return out


if __name__ == "__main__":
    from scipy.stats import chi2
    with ProcessPoolExecutor(10) as ex:
        R = list(ex.map(work, range(50)))
    res = {}
    for c in CTL:
        for a in GRID:
            x = [r for rr in R for r in rr if r[0] == c and r[1] == a]
            n = np.concatenate([r[2] for r in x]); c2 = np.concatenate([r[3] for r in x]); eta = np.abs(np.concatenate([r[4] for r in x])); pt = np.concatenate([r[5] for r in x])
            ok = np.isfinite(c2); ndf = 2 * n - 5; x2 = c2 / ndf; p = chi2.sf(c2, ndf)
            b = {"pt1-2": ok & (pt < 2), "pt2-5": ok & (pt >= 2) & (pt < 5), "pt>5": ok & (pt >= 5)}
            res[f"{c}|{a}"] = {"n": int(ok.sum()), "median_p_all": float(np.median(p[ok])),
                               "median_chi2ndf": {k: float(np.median(x2[v])) for k, v in b.items()}, "n_bin": {k: int(v.sum()) for k, v in b.items()},
                               "frac_chi2ndf_lt10": float((x2[ok] < 10).mean()), "frac_lt2": float((x2[ok] < 2).mean())}
            q = res[f"{c}|{a}"]
            print(f"{c:14s} a_ms {a:4.2f}: median p {q['median_p_all']:.4f}  median chi2/ndf " + "  ".join(f"{k} {v:.4f}" for k, v in q["median_chi2ndf"].items())
                  + f"  share < 10: {q['frac_chi2ndf_lt10']:.4f}  < 2: {q['frac_lt2']:.4f}  n {q['n']}")
    g = [res[f"S0_true_along|{a}"]["median_chi2ndf"] for a in GRID]
    r = np.array([x["pt1-2"] / x["pt>5"] for x in g])
    i = int(np.argmax(r <= 1.0)) if (r <= 1.0).any() else None
    a_ms = None if not i else round(float(np.interp(1.0, r[i - 1:i + 1][::-1], GRID[i - 1:i + 1][::-1])), 3)
    print("ratio of medians (1-2 GeV over > 5 GeV):", dict(zip(GRID, r.round(3).tolist())))
    d = ROOT / "outputs/phase2_exploratory/b1_refit_ms"; d.mkdir(parents=True, exist_ok=True)
    (d / "calibration.json").write_text(json.dumps({"rule": __doc__, "a_ms": a_ms, "a_ms_rule1": 0.0, "windows": "signal g = 0-49 (tuning set)", "scan": res}, indent=1))
    print("a_ms =", a_ms)
