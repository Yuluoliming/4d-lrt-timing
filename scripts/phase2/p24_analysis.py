"""Phase 2 Step 4: metrics of the production (data/phase2/production) with the frozen definitions.

Per set (test, slow, ttbar), control and run (pipeline-acceptance), pooled over windows with the window-level bootstrap
(seed [20261218, 0xB007], 1000 resamples, 95% percentile intervals, ratio of sums):
  counts     triplets, CA nodes / links, candidates before ambiguity, kept candidates (per window mean, and as ratios
             S0 / X and S0_gate / X on the same windows)
  points     'all' (every kept candidate with a finite fit), WP1 and WP2 (configs/prereg_phase2_v1.json); efficiency at
             purity >= 0.50 / 0.75 on the full and residual denominators, fake rate, displaced fake rate (candidates
             with reco |d0| > 3 mm), duplicate rate; paired differences to S0 and to S0_gate
  frontier   the prereg grid min_hits x chi2/ndf max
  truth bins efficiency vs |d0|, r_prod, pT, species (signal sets); vs arrival delay of the first hit (slow)
  ttbar      prompt efficiency / fake rate of ours (WP1, all) against the released ACTS CKF tracks (pT > 1, |d0| < 3)
Output: outputs/phase2/phase2_metrics_body.json (assembled into phase2_metrics.json by p24_finalize.py)
Usage: python -I scripts/phase2/p24_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401

PROD = ROOT / "data/phase2/production"
PRE = json.loads((ROOT / "configs/prereg_phase2_v1.json").read_text(encoding="utf-8"))
OUT = ROOT / "outputs/phase2"
N_BOOT = 1000
PUR = (0.5, 0.75)
WPS = {"WP1": PRE["chainer"]["working_points"]["WP1"], "WP2": PRE["chainer"]["working_points"]["WP2"]}
GRID_H = PRE["metrics"]["frontier_grid"]["min_hits"]
GRID_C = [np.inf if c == "inf" else float(c) for c in PRE["metrics"]["frontier_grid"]["chi2ndf_max"]]
BINS = {k: [np.inf if v == "inf" else float(v) for v in vals] for k, vals in PRE["metrics"]["truth_bins"].items()
        if k in ("abs_d0_mm", "r_prod_mm", "pt_gev")}
DELAY_BINS = [-np.inf, 0.25, 0.5, 1.0, 2.0, np.inf]


class Boot:
    def __init__(self, n):
        rng = np.random.default_rng([20261218, 0xB007])
        self.C = np.stack([np.bincount(r, minlength=n) for r in rng.integers(0, n, size=(N_BOOT, n))]).astype(np.float64)

    def ratio(self, num, den):
        num = np.asarray(num, np.float64); den = np.asarray(den, np.float64)
        v = num.sum() / den.sum() if den.sum() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (self.C @ num) / (self.C @ den)
        return [float(v), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]

    def diff(self, n1, n2, den):
        """(sum n1 - sum n2) / sum den, paired."""
        n1 = np.asarray(n1, float); n2 = np.asarray(n2, float); den = np.asarray(den, float)
        v = (n1.sum() - n2.sum()) / den.sum() if den.sum() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (self.C @ (n1 - n2)) / (self.C @ den)
        return [float(v), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]


def load_run(z, k):
    if f"{k}/nh" not in z.files:
        return None
    return {"nh": z[f"{k}/nh"].astype(np.int64), "fit": z[f"{k}/fit"], "chi2": z[f"{k}/chi2ndf"], "maj": z[f"{k}/maj"],
            "pur": z[f"{k}/pur"]}


def point_sel(r, pt):
    ok = np.isfinite(r["fit"][:, 0])
    if pt is None:
        return ok
    return ok & (r["nh"] >= pt["min_hits"]) & (r["chi2"] < (np.inf if pt["chi2ndf_max"] == "inf" else pt["chi2ndf_max"]))


def per_window_point(r, sel, denoms):
    """Counts of one window at one selection: per purity threshold, found per denominator, selected, good, displaced."""
    rd0 = np.abs(r["fit"][:, 1])
    out = {}
    for thr in PUR:
        good = sel & (r["pur"] >= thr) & (r["maj"] >= 0)
        matched = np.unique(r["maj"][good])
        d = {"n_sel": int(sel.sum()), "n_good": int(good.sum()), "n_matched": int(len(matched)),
             "n_dsel": int((sel & (rd0 > 3)).sum()), "n_dgood": int((good & (rd0 > 3)).sum())}
        for nm, keys in denoms.items():
            d[f"found_{nm}"] = np.isin(keys, matched)
        out[thr] = d
    return out


def pooled(bt, rows, nm, thr):
    """Efficiency / fake / displaced fake / duplicate of a list of per-window dicts (same windows, bootstrap)."""
    f = np.array([r[thr][f"found_{nm}"].sum() for r in rows]); d = np.array([len(r[thr][f"found_{nm}"]) for r in rows])
    ns = np.array([r[thr]["n_sel"] for r in rows]); ng = np.array([r[thr]["n_good"] for r in rows])
    nds = np.array([r[thr]["n_dsel"] for r in rows]); ndg = np.array([r[thr]["n_dgood"] for r in rows])
    nm_ = np.array([r[thr]["n_matched"] for r in rows])
    return {"eff": bt.ratio(f, d), "found": int(f.sum()), "den": int(d.sum()), "fake": bt.ratio(ns - ng, ns),
            "displaced_fake": bt.ratio(nds - ndg, nds), "dup": bt.ratio(ng - nm_, ng), "n_sel_per_window": float(ns.mean()),
            "n_dsel_per_window": float(nds.mean())}


def analyse_signal(set_name, controls, pipes):
    wins = sorted(p for p in (PROD / set_name).glob("g*") if (p / "truth.npz").exists())
    wins = [p for p in wins if all((p / f"{c}.npz").exists() for c in controls)]
    n = len(wins)
    bt = Boot(n)
    res = {"windows": [p.name for p in wins], "n_windows": n, "controls": {}}
    truth = [dict(np.load(p / "truth.npz")) for p in wins]
    den = {"full": [t["keys"][t["n_layers"] >= 5] for t in truth],
           "residual": [t["keys"][t["n_layers_unused"] >= 5] for t in truth]}
    per = {}       # (control, run, point) -> list over windows
    counts = {}
    for c in controls:
        res["controls"][c] = {}
        for p in pipes:
            k = f"{p}-LRT"
            rows = {pt: [] for pt in ["all", "WP1", "WP2"] + [f"g{h}_{cc}" for h in GRID_H for cc in GRID_C]}
            cnt = {q: [] for q in ("n_triplets", "nodes", "links", "n_candidates", "n_kept", "n_outlier_hits")}
            tms = {q: [] for q in ("prep", "emit", "chain", "ambiguity", "fit")}
            truth_rows = []
            for i, wp in enumerate(wins):
                z = np.load(wp / f"{c}.npz")
                meta = json.loads(str(z["meta"]))
                r = load_run(z, k)
                if r is None:
                    break
                ri = meta["runs"][k]
                for q in ("n_triplets", "n_candidates", "n_kept", "n_outlier_hits"):
                    cnt[q].append(ri[q])
                cnt["nodes"].append(ri["graph"].get("nodes", 0)); cnt["links"].append(ri["graph"].get("links", 0))
                tms["prep"].append(meta["t_prep"]); tms["emit"].append(meta["t_emit"])
                for q in ("chain", "ambiguity", "fit"):
                    tms[q].append(ri["time"][q])
                dn = {"full": den["full"][i], "residual": den["residual"][i]}
                rows["all"].append(per_window_point(r, point_sel(r, None), dn))
                for wn, wpd in WPS.items():
                    rows[wn].append(per_window_point(r, point_sel(r, wpd), dn))
                for h in GRID_H:
                    for cc in GRID_C:
                        rows[f"g{h}_{cc}"].append(per_window_point(r, point_sel(r, {"min_hits": h, "chi2ndf_max": cc}), dn))
                truth_rows.append(rows["all"][-1])
            if len(cnt["n_kept"]) < n:
                continue
            per[(c, k)] = rows
            counts[(c, k)] = cnt
            out = {"counts_per_window_mean": {q: float(np.mean(v)) for q, v in cnt.items()},
                   "time_s_per_window_mean": {q: float(np.mean(v)) for q, v in tms.items()},
                   "points": {}}
            for pt in ("all", "WP1", "WP2"):
                out["points"][pt] = {f"pur{int(thr * 100)}": {nm: pooled(bt, rows[pt], nm, thr) for nm in ("full", "residual")}
                                     for thr in PUR}
            out["frontier"] = [{"min_hits": h, "chi2ndf_max": ("inf" if cc == np.inf else cc),
                                **{f"pur{int(thr * 100)}": {nm: pooled(bt, rows[f"g{h}_{cc}"], nm, thr) for nm in ("full", "residual")}
                                   for thr in PUR}} for h in GRID_H for cc in GRID_C]
            res["controls"][c][k] = out
    # ratios and paired differences against S0 and S0_gate
    for ref in ("S0", "S0_gate"):
        for (c, k), cnt in counts.items():
            if (ref, k) not in counts:
                continue
            rc = counts[(ref, k)]
            o = res["controls"][c][k].setdefault(f"vs_{ref}", {})
            for q in ("n_triplets", "links", "n_candidates", "n_kept"):
                o[f"{q}_ratio_ref_over_X"] = bt.ratio(rc[q], cnt[q])
            for pt in ("all", "WP1", "WP2"):
                for thr in PUR:
                    for nm in ("full", "residual"):
                        fx = np.array([r[thr][f"found_{nm}"].sum() for r in per[(c, k)][pt]])
                        fr = np.array([r[thr][f"found_{nm}"].sum() for r in per[(ref, k)][pt]])
                        dd = np.array([len(r[thr][f"found_{nm}"]) for r in per[(c, k)][pt]])
                        xo = np.concatenate([r[thr][f"found_{nm}"] for r in per[(c, k)][pt]])
                        ro = np.concatenate([r[thr][f"found_{nm}"] for r in per[(ref, k)][pt]])
                        o[f"d_eff_{pt}_pur{int(thr * 100)}_{nm}"] = bt.diff(fx, fr, dd) + [int((xo & ~ro).sum()), int((ro & ~xo).sum())]
    # truth bins (full denominator, purity 0.5)
    tb = {}
    allt = {f: np.concatenate([t[f][t["n_layers"] >= 5] for t in truth]) for f in
            ("abs_d0", "r_prod", "pt", "species", "delay_first_hit_ns")}
    win_of = np.concatenate([np.full(int((t["n_layers"] >= 5).sum()), i) for i, t in enumerate(truth)])
    for (c, k), rows in per.items():
        if not k.startswith("full"):
            continue
        tb[f"{c}|{k}"] = {}
        for pt in ("all", "WP1", "WP2"):
            found = np.concatenate([r[0.5]["found_full"] for r in rows[pt]])
            d = {}
            for f, edges in (("abs_d0", BINS["abs_d0_mm"]), ("r_prod", BINS["r_prod_mm"]), ("pt", BINS["pt_gev"]),
                             ("delay_first_hit_ns", DELAY_BINS)):
                v = allt[f]; rowsb = []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (v >= lo) & (v < hi)
                    nb_ = np.bincount(win_of[m], minlength=n); fb = np.bincount(win_of[m], weights=found[m].astype(float), minlength=n)
                    rowsb.append({"lo": lo if np.isfinite(lo) else "-inf", "hi": hi if np.isfinite(hi) else "inf",
                                  "n": int(m.sum()), "eff": bt.ratio(fb, nb_) if m.sum() else None})
                d[f] = rowsb
            sp = []
            for s_ in range(5):
                m = allt["species"] == s_
                nb_ = np.bincount(win_of[m], minlength=n); fb = np.bincount(win_of[m], weights=found[m].astype(float), minlength=n)
                sp.append({"species": ["pi", "K", "p", "e/mu", "other"][s_], "n": int(m.sum()),
                           "eff": bt.ratio(fb, nb_) if m.sum() else None})
            d["species"] = sp
            tb[f"{c}|{k}"][pt] = d
    res["truth_bins"] = tb
    res["denominators"] = {"full": int(sum(len(x) for x in den["full"])), "residual": int(sum(len(x) for x in den["residual"]))}
    return res


def analyse_ttbar(controls, set_name="ttbar"):
    wins = sorted(p for p in (PROD / set_name).glob("j*") if (p / "truth.npz").exists())
    wins = [p for p in wins if all((p / f"{c}.npz").exists() for c in controls)]
    n = len(wins); bt = Boot(n)
    res = {"events": [p.name for p in wins], "n_events": n, "controls": {}}
    tr = [dict(np.load(p / "truth.npz")) for p in wins]
    dens = [t["keys"][t["n_layers"] >= 5] for t in tr]
    acts_rows = {"all": [], "pt_gt1_absd0_lt3": []}
    for t, dk in zip(tr, dens):
        r = {"nh": t["acts_nh"], "fit": np.c_[t["acts_pt"], t["acts_d0"]], "chi2": np.zeros(len(t["acts_pt"])),
             "maj": t["acts_maj"], "pur": t["acts_pur"]}
        acts_rows["all"].append(per_window_point(r, np.ones(len(t["acts_pt"]), bool), {"full": dk}))
        acts_rows["pt_gt1_absd0_lt3"].append(per_window_point(r, (t["acts_pt"] > 1) & (np.abs(t["acts_d0"]) < 3), {"full": dk}))
    res["acts_ckf"] = {nm: {f"pur{int(thr * 100)}": pooled(bt, rows, "full", thr) for thr in PUR} for nm, rows in acts_rows.items()}
    for c in controls:
        rows = {"all": [], "WP1": [], "WP1_pt_d0": []}
        tm = []
        for p, dk in zip(wins, dens):
            z = np.load(p / f"{c}.npz"); r = load_run(z, "full-prompt")
            meta = json.loads(str(z["meta"])); tm.append(meta["runs"]["full-prompt"]["time"])
            rows["all"].append(per_window_point(r, point_sel(r, None), {"full": dk}))
            s1 = point_sel(r, WPS["WP1"])
            rows["WP1"].append(per_window_point(r, s1, {"full": dk}))
            rows["WP1_pt_d0"].append(per_window_point(r, s1 & (r["fit"][:, 0] > 1) & (np.abs(r["fit"][:, 1]) < 3), {"full": dk}))
        res["controls"][c] = {pt: {f"pur{int(thr * 100)}": pooled(bt, rr, "full", thr) for thr in PUR} for pt, rr in rows.items()}
    return res


if __name__ == "__main__":
    plan = PRE["production"]
    body = {}
    for set_name in ("test", "slow"):
        cs = [c for c, v in plan[set_name]["controls"].items()]
        pipes = sorted({pp for v in plan[set_name]["controls"].values() for pp in v["pipes"]})
        if (PROD / set_name).exists():
            body[set_name] = analyse_signal(set_name, cs, pipes)
            print(f"{set_name}: {body[set_name]['n_windows']} windows", flush=True)
    if (PROD / "ttbar").exists():
        body["ttbar"] = analyse_ttbar(list(plan["ttbar"]["controls"]))
        print(f"ttbar: {body['ttbar']['n_events']} events", flush=True)
    (OUT / "phase2_metrics_body.json").write_text(json.dumps(body, indent=1, default=float))
    print("wrote", OUT / "phase2_metrics_body.json")
