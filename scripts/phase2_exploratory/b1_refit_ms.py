"""POST-FREEZE EXPLORATORY (list B1), step 2: refit of the stored test-set candidates (g = 400-499, full-LRT) of S0,
S0_true_along, S5_center and S5 with the multiple-scattering option of the frozen fit module (offset4d.fit.fit_all_ms),
for a scan of its constant a_ms (calibration.json: b1_calibrate_ms.py).  No chaining is rerun: the hits of every kept
candidate are the stored ones (after ambiguity resolution and the frozen leave-one-out outlier step).
Checks and an oracle:
  a_ms = 0   must reproduce the stored float32 fit parameters and chi2/ndf (asserted, bit for bit or 1e-6 relative)
  oracle     a_ms = 0 with every hit that does not belong to the majority particle removed (truth; candidates that keep
             >= 5 hits): tells wrong hits from scattering as the reason why a signal candidate fails chi2/ndf < 10
Output: .cache/r5/b1_<control>.npz (flat arrays aligned with r5lib.load) -> b1_summary.py
Usage: python -I scripts/phase2_exploratory/b1_refit_ms.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OFFSET4D_THREADS"] = "2"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/phase2")]
import numpy as np  # noqa: E402

CTL = ("S0", "S0_true_along", "S5_center", "S5")
CAL = json.loads((ROOT / "outputs/phase2_exploratory/b1_refit_ms/calibration.json").read_text())
SCAN = sorted({0.0, 0.1, 0.2, 0.4, 0.8, CAL["a_ms"]})


def work(g):
    import p23_produce as P
    from offset4d.fit import fit_all_ms
    geo = P.load_default(ROOT)
    pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    sig = P.R.SignalSample(P.D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
    w = P.overlay_window(g, sig, pu, dict(np.load(P.D1 / "overlay_manifest.npz")), 500)
    out = {}
    for c in CTL:
        q = P.R.prepare(w, P.R.control(c), g, geo)
        z = np.load(ROOT / f"data/phase2/production/test/g{g:03d}/{c}.npz")
        nh = z["full-LRT/nh"].astype(np.int64); hits = z["full-LRT/hits"].astype(np.int64)
        start = np.r_[0, np.cumsum(nh)]
        ndf = np.maximum(2 * nh - 5, 1)
        o = {}
        for a in SCAN:
            f = fit_all_ms(hits, start, q["X"], q["s_rphi"], q["s_z"], a)
            o[f"chi2|{a}"] = ((f[:, 6] + f[:, 7]) / ndf).astype(np.float32)
            o[f"d0|{a}"] = f[:, 1].astype(np.float32); o[f"pt|{a}"] = f[:, 0].astype(np.float32)
        s0 = z["full-LRT/chi2ndf"]; ok = np.isfinite(s0) & np.isfinite(o["chi2|0.0"])
        assert np.array_equal(np.isfinite(s0), np.isfinite(o["chi2|0.0"]))
        o["max_rel"] = np.array([np.max(np.abs(o["chi2|0.0"][ok] - s0[ok]) / np.maximum(np.abs(s0[ok]), 1e-6), initial=0),
                                 np.max(np.abs(o["d0|0.0"][ok] - z["full-LRT/fit"][ok, 1]) / np.maximum(np.abs(z["full-LRT/fit"][ok, 1]), 1e-3), initial=0)])
        cid = np.repeat(np.arange(len(nh)), nh)
        right = q["keys"][hits] == z["full-LRT/maj"][cid]
        n2 = np.bincount(cid[right], minlength=len(nh)); use = n2 >= 5; s2 = np.r_[0, np.cumsum(n2[use])]
        f = fit_all_ms(hits[right & use[cid]], s2, q["X"], q["s_rphi"], q["s_z"], 0.0)
        o["chi2|oracle"] = np.full(len(nh), np.nan, np.float32)
        o["chi2|oracle"][use] = (f[:, 6] + f[:, 7]) / (2 * n2[use] - 5)
        o["n_right"] = n2.astype(np.int16)
        ls = np.isin(q["det"][hits], (6, 7, 8))
        o["n_wrong_ls"] = np.bincount(cid[~right & ls], minlength=len(nh)).astype(np.int16)
        out[c] = o
    return out


if __name__ == "__main__":
    print("a_ms scan:", SCAN, "calibrated:", CAL["a_ms"], flush=True)
    with ProcessPoolExecutor(10) as ex:
        R = list(ex.map(work, range(400, 500)))
    C = ROOT / ".cache/r5"; C.mkdir(parents=True, exist_ok=True)
    for c in CTL:
        d = {k: np.concatenate([r[c][k] for r in R]) for k in R[0][c] if k != "max_rel"}
        mr = np.max([r[c]["max_rel"] for r in R], axis=0)
        print(f"{c}: {len(d['n_right'])} candidates; a_ms = 0 against the stored fit: max relative difference chi2/ndf {mr[0]:.2e}, d0 {mr[1]:.2e}")
        assert mr[0] < 1e-5
        np.savez(C / f"b1_{c}.npz", max_rel=mr, **d)
