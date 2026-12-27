"""Cross-host check of the Phase 2 production.

The Windows timing benchmark (data/phase2/timing/test, g = 400-409, every control) repeats on Windows the windows that
the Mac produced for the light controls (data/phase2/production/test after the merge, meta host Darwin-arm64), so each
light control is compared Windows vs Mac on 10 windows (the prereg asks for >= 2: g = 400, 401 of S3b and S5).  S0,
S0_true_along and S2_50 are Windows on both sides (a same-host repeat).  Agreement: every integer array identical, float
arrays within 1e-9 relative (NaN at the same places), the meta counts (rows, space points, keep fraction, triplets,
graph nodes / links, candidates, kept, outlier hits) equal.
'registered' is the prereg check (g = 400, 401 of S3b and S5 under that rule).  The extended check (every control,
10 windows) also records, per pair, how many stored float values differ, by how many float32 ULP (fit and chi2/ndf are
stored as float32, whose resolution 6e-8..1.2e-7 is coarser than 1e-9), and whether any analysis cut decision changes
(chi2/ndf < 2, 5, 10, 30, 100; reco |d0| > 3, 10, 30, 100, 300 mm; reco pT > 1, 2, 5, 10 GeV).
Writes outputs/phase2/crosscheck/crosshost.json.  Usage: python -I scripts/phase2/p24_crosshost.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TIM = ROOT / "data/phase2/timing/test"
PROD = ROOT / "data/phase2/production/test"
OUT = ROOT / "outputs/phase2/crosscheck"
META_KEYS = ("control", "n_rows", "n_sp", "keep_frac", "n_triplets_any")
RUN_KEYS = ("n_triplets", "graph", "n_candidates", "n_kept", "n_outlier_hits")
REGISTERED = [(w, c) for w in ("g400", "g401") for c in ("S3b", "S5")]
CUTS_CHI2 = (2.0, 5.0, 10.0, 30.0, 100.0)
CUTS_D0 = (3.0, 10.0, 30.0, 100.0, 300.0)
CUTS_PT = (1.0, 2.0, 5.0, 10.0)


def cut_flips(za, zb):
    n = 0
    runs = {k.rsplit("/", 1)[0] for k in za.files if k.endswith("/fit")}
    for r in runs:
        ca, cb, fa, fb = za[f"{r}/chi2ndf"], zb[f"{r}/chi2ndf"], za[f"{r}/fit"], zb[f"{r}/fit"]
        if ca.shape != cb.shape or fa.shape != fb.shape:
            return None
        n += sum(int(((ca < t) != (cb < t)).sum()) for t in CUTS_CHI2)
        n += sum(int(((np.abs(fa[:, 1]) > t) != (np.abs(fb[:, 1]) > t)).sum()) for t in CUTS_D0)
        n += sum(int(((fa[:, 0] > t) != (fb[:, 0] > t)).sum()) for t in CUTS_PT)
    return n


def compare_npz(a, b):
    za, zb = np.load(a), np.load(b)
    ma, mb = json.loads(str(za["meta"])), json.loads(str(zb["meta"]))
    bad, max_rel, n_fdiff, max_ulp = [], 0.0, 0, 0.0
    if sorted(za.files) != sorted(zb.files):
        bad.append("array names")
    for k in sorted(set(za.files) & set(zb.files) - {"meta"}):
        x, y = za[k], zb[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            bad.append(f"{k} shape/dtype"); continue
        if x.dtype.kind == "f":
            nx, ny = np.isnan(x), np.isnan(y)
            if not np.array_equal(nx, ny):
                bad.append(f"{k} nan"); continue
            xx, yy = x[~nx].astype(np.float64), y[~ny].astype(np.float64)
            if len(xx):
                dif = xx != yy
                n_fdiff += int(dif.sum())
                if dif.any():
                    sp = np.spacing(np.maximum(np.abs(x[~nx][dif]), np.abs(y[~ny][dif])))
                    max_ulp = max(max_ulp, float((np.abs(xx[dif] - yy[dif]) / sp.astype(np.float64)).max()))
                rel = np.abs(xx - yy) / np.maximum(np.maximum(np.abs(xx), np.abs(yy)), 1e-300)
                rel[(xx == 0) & (yy == 0)] = 0.0
                max_rel = max(max_rel, float(rel.max()))
                if rel.max() > 1e-9:
                    bad.append(f"{k} float")
        elif not np.array_equal(x, y):
            bad.append(k)
    for q in META_KEYS:
        if ma.get(q) != mb.get(q):
            bad.append(f"meta {q}")
    for run in set(ma.get("runs", {})) | set(mb.get("runs", {})):
        ra, rb = ma.get("runs", {}).get(run, {}), mb.get("runs", {}).get(run, {})
        for q in RUN_KEYS:
            if ra.get(q) != rb.get(q):
                bad.append(f"meta {run} {q}")
    return {"agree": not bad, "differences": bad, "max_rel_float": max_rel, "hosts": [ma.get("host"), mb.get("host")],
            "threads": [ma.get("threads"), mb.get("threads")],
            "int_and_counts_agree": not [b for b in bad if not b.endswith(" float")],
            "n_float_values_differ": n_fdiff, "max_ulp": max_ulp, "cut_flips": cut_flips(za, zb)}


def main():
    rep = {"pairs": {}, "summary": {}}
    for wd in sorted(TIM.glob("g*")):
        for f in sorted(wd.glob("*.npz")):
            if f.name == "truth.npz" or f.name.endswith(".tmp.npz"):
                continue
            g = PROD / wd.name / f.name
            if g.exists():
                rep["pairs"][f"{wd.name}/{f.name}"] = compare_npz(f, g)
        if (wd / "truth.npz").exists() and (PROD / wd.name / "truth.npz").exists():
            za, zb = np.load(wd / "truth.npz"), np.load(PROD / wd.name / "truth.npz")
            ok = sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f")
                                                              for k in za.files)
            rep["pairs"][f"{wd.name}/truth.npz"] = {"agree": bool(ok)}
    by_ctl = {}
    for k, v in rep["pairs"].items():
        c = k.split("/")[1][:-4]
        s = by_ctl.setdefault(c, {"windows": 0, "agree": 0, "hosts": set(), "max_rel_float": 0.0})
        s["windows"] += 1; s["agree"] += int(v["agree"])
        s["hosts"].update(h for h in v.get("hosts", []) if h)
        s["max_rel_float"] = max(s["max_rel_float"], v.get("max_rel_float", 0.0))
    rep["summary"] = {c: {**s, "hosts": sorted(s["hosts"])} for c, s in sorted(by_ctl.items())}
    rep["all_agree"] = all(v["agree"] for v in rep["pairs"].values())
    reg = {f"{w}/{c}.npz": rep["pairs"].get(f"{w}/{c}.npz") for w, c in REGISTERED}
    rep["registered"] = {"rule": "prereg production.cross_host: g = 400, 401 of S3b and S5; integer arrays identical, "
                                 "floats within 1e-9 relative, meta counts equal",
                         "pairs": {k: (v["agree"] if v else None) for k, v in reg.items()},
                         "hosts_differ": {k: (len(set(v["hosts"])) == 2 if v else None) for k, v in reg.items()}}
    rep["registered_agree"] = all(v and v["agree"] and len(set(v["hosts"])) == 2 for v in reg.values())
    ctl = [v for k, v in rep["pairs"].items() if not k.endswith("truth.npz")]
    rep["extended"] = {"n_pairs": len(ctl), "strict_agree": sum(v["agree"] for v in ctl),
                       "float_only_differences": sum((not v["agree"]) and v["int_and_counts_agree"] for v in ctl),
                       "int_and_counts_agree_all": all(v["int_and_counts_agree"] for v in ctl),
                       "float_values_differ": sum(v["n_float_values_differ"] for v in ctl),
                       "max_ulp": max(v["max_ulp"] for v in ctl),
                       "max_rel_float": max(v["max_rel_float"] for v in ctl),
                       "cut_flips": sum(v["cut_flips"] or 0 for v in ctl),
                       "cut_flips_unknown": sum(v["cut_flips"] is None for v in ctl)}
    rep["n_pairs"] = len(rep["pairs"])
    rep["n_cross_host_pairs"] = sum(1 for v in rep["pairs"].values() if len(set(v.get("hosts", []))) == 2)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crosshost.json").write_text(json.dumps(rep, indent=1))
    print(f"pairs {rep['n_pairs']} (cross-host {rep['n_cross_host_pairs']}), all agree: {rep['all_agree']}, "
          f"registered agree: {rep['registered_agree']}")
    print("extended:", rep["extended"])
    for c, s in rep["summary"].items():
        print(f"  {c:18s} {s['agree']}/{s['windows']}  hosts {s['hosts']}  max rel float {s['max_rel_float']:.1e}")


if __name__ == "__main__":
    main()
