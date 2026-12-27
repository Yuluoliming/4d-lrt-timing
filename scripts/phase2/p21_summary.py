"""Summary of the P2.1 5-event prototype (outputs/phase2/prototype/p21_*.json) -> outputs/phase2/prototype/p21_summary.json.

  * pooled over the tuning windows: emitted triplets, CA graph, candidates, kept candidates, per-stage times, memory
  * efficiency / fake / duplicate rates (purity >= 0.50 and >= 0.75); full-LRT on the prereg signal denominator,
    residual-LRT also on the residual denominator (prereg particles with >= 5 layers of hits NOT used by the first-pass
    prompt tracks; recomputed here from the rebuilt windows, same particle order as the stored rows)
  * frontier pooled over windows; the S0 operating point (highest efficiency at purity >= 0.5 with fake rate <= 5%) and
    every scenario at that point
  * nesting of the emitted triplet counts (S3b <= S0, S4 <= S3b, S5 <= S0_true_along)
  * ttbar events: our S0 chain (full-hit, prompt acceptance) vs the released ACTS CKF tracks on the same hits
Usage: python -I scripts/phase2/p21_summary.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/phase2"))
P = ROOT / "outputs/phase2/prototype"
OUT = P / "p21_summary.json"
FAKE_MAX = 0.05


def load(pattern):
    return [json.loads(f.read_text()) for f in sorted(P.glob(pattern))]


sig = load("p21_signal_g*_*.json")
tt = load("p21_ttbar_j*_*.json")
R = {"windows_signal": sorted({r["g"] for r in sig}), "events_ttbar": sorted({r["j"] for r in tt})}

# ------------------------------------------------------------------ residual denominators (rebuild the windows)
res_den = {}
if sig:
    import p21_prototype as PT
    from offset4d.p1event import daughters
    from offset4d.window import Store, overlay_window
    sys.path.insert(0, str(ROOT / "scripts/phase1"))
    from p1_controls import Signal
    S = Signal()
    pu = {s: Store(PT.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    man = dict(np.load(PT.D1 / "overlay_manifest.npz"))
    for g in R["windows_signal"]:
        w = overlay_window(g, S, pu, man, 500)
        p, _ = S.particles(g)
        sel, kin = daughters(p)
        ok = sel & (kin["pt"] > 1.0) & (kin["r_prod"] <= 260.0)
        d_all = np.sort(kin["pid"][ok].astype(np.int64))
        keys = PT.hit_keys(w)
        den = d_all[PT.n_layers(keys, w["lid"], d_all) >= 5]
        un = ~w["used"].astype(bool)
        nl_un = PT.n_layers(keys[un], w["lid"][un], den) if len(den) else np.zeros(0, np.int64)
        res_den[g] = {"denominator": den.tolist(), "ge5_unused": (nl_un >= 5).tolist(),
                      "n_layers_unused": nl_un.tolist()}
    R["residual_denominator"] = {g: {"prereg": len(v["denominator"]), "ge5_unused_layers": int(np.sum(v["ge5_unused"]))}
                                 for g, v in res_den.items()}


def pooled(rows, key="pur50"):
    """rows: metric dicts with found / denominator / fake_rate / n_candidates / duplicate_rate."""
    f = sum(r[key]["found"] for r in rows); d = sum(r[key]["denominator"] for r in rows)
    nc = sum(r["n_candidates"] for r in rows)
    nf = sum(r[key]["fake_rate"] * r["n_candidates"] for r in rows)
    return {"efficiency": f / d if d else None, "found": f, "denominator": d,
            "fake_rate": nf / nc if nc else None, "n_candidates": nc,
            "duplicate_rate": float(np.mean([r[key]["duplicate_rate"] for r in rows]))}


by = defaultdict(list)
for r in sig:
    by[r["scenario"]].append(r)
scen_out = {}
for sc, rows in by.items():
    rows = sorted(rows, key=lambda r: r["g"])
    o = {"windows": [r["g"] for r in rows],
         "triplets_mean": {k: float(np.mean([r["per_bit_triplets"][k] for r in rows])) for k in rows[0]["per_bit_triplets"]},
         "time_s_mean": {"emit": float(np.mean([r["time_s"]["emit"] for r in rows]))},
         "emitted_gb_mean": float(np.mean([r["emitted_bytes_gb"] for r in rows])), "runs": {}}
    for run in rows[0]["runs"]:
        rr = [r["runs"][run] for r in rows]
        o["runs"][run] = {
            "graph_nodes_mean": float(np.mean([x["graph"]["nodes"] for x in rr])),
            "graph_links_mean": float(np.mean([x["graph"]["links"] for x in rr])),
            "candidates_before_ambiguity_mean": float(np.mean([x["candidates_before_ambiguity"] for x in rr])),
            "kept_mean": float(np.mean([x["kept"] for x in rr])),
            "time_s_mean": {k: float(np.mean([x["time_s"][k] for x in rr])) for k in ("ca", "ambiguity", "fit")},
            "fit_failed": int(sum(x["fit_failed"] for x in rr)),
            "all": {k: pooled([x["all"] for x in rr], k) for k in ("pur50", "pur75")},
            "frontier": [],
        }
        for i, fp in enumerate(rr[0]["frontier"]):
            pts = [x["frontier"][i] for x in rr]
            o["runs"][run]["frontier"].append({"min_hits": fp["min_hits"], "chi2ndf_max": fp["chi2ndf_max"],
                                               **{k: pooled(pts, k) for k in ("pur50", "pur75")}})
        if run.startswith("residual") and res_den:
            # residual efficiency on the residual denominator, all kept candidates (rows stored in denominator order)
            for k in ("pur50", "pur75"):
                f = d = 0
                for r, x in zip(rows, rr):
                    m = np.array(res_den[r["g"]]["ge5_unused"], bool)
                    found = np.array([p_[4] for p_ in x[f"particles_{k}"]], bool)
                    assert len(found) == len(m), (r["g"], len(found), len(m))
                    f += int(found[m].sum()); d += int(m.sum())
                o["runs"][run][f"efficiency_residual_denominator_{k}"] = {"found": f, "denominator": d,
                                                                         "efficiency": f / d if d else None}
    scen_out[sc] = o
R["signal"] = scen_out

# operating point fixed on S0 (per pipeline), applied to every scenario
if "S0" in scen_out:
    R["operating_point"] = {}
    for run, ro in scen_out["S0"]["runs"].items():
        ok = [f for f in ro["frontier"] if f["pur50"]["fake_rate"] is not None and f["pur50"]["fake_rate"] <= FAKE_MAX]
        if not ok:
            R["operating_point"][run] = None
            continue
        best = max(ok, key=lambda f: (f["pur50"]["efficiency"], -f["pur50"]["fake_rate"]))
        op = {"min_hits": best["min_hits"], "chi2ndf_max": best["chi2ndf_max"], "by_scenario": {}}
        for sc, so in scen_out.items():
            f = next(x for x in so["runs"][run]["frontier"] if x["min_hits"] == best["min_hits"] and x["chi2ndf_max"] == best["chi2ndf_max"])
            op["by_scenario"][sc] = {k: f[k] for k in ("pur50", "pur75")}
        R["operating_point"][run] = op

# nesting of emitted triplets
nest = []
for g in R["windows_signal"]:
    t = {r["scenario"]: r["per_bit_triplets"] for r in sig if r["g"] == g}
    for a, b in (("S3b", "S0"), ("S4", "S3b"), ("S5", "S0_true_along")):
        if a in t and b in t:
            for k in t[a]:
                nest.append({"g": g, "subset": a, "superset": b, "bit": k, "n_sub": t[a][k], "n_sup": t[b][k],
                             "ok": t[a][k] <= t[b][k]})
R["nesting_counts_ok"] = all(n["ok"] for n in nest)
R["nesting_counts"] = nest

# ttbar: ours vs ACTS CKF
if tt:
    rows = sorted(tt, key=lambda r: r["j"])
    ours = [r["runs"]["full-prompt"] for r in rows]
    R["ttbar"] = {
        "events": [r["j"] for r in rows], "denominator": int(sum(r["n_denominator"] for r in rows)),
        "ours_all_kept": {k: pooled([o["all"] for o in ours], k) for k in ("pur50", "pur75")},
        "acts_all": {k: pooled([r["acts_ckf"]["all"] for r in rows], k) for k in ("pur50", "pur75")},
        "acts_pt1_d03": {k: pooled([r["acts_ckf"]["pt_gt1_absd0_lt3"] for r in rows], k) for k in ("pur50", "pur75")},
        "acts_tracks": int(sum(r["acts_ckf"]["n_tracks"] for r in rows)),
        "ours_frontier": [],
        "time_s_mean": {"emit": float(np.mean([r["time_s"]["emit"] for r in rows])),
                        "ca": float(np.mean([o["time_s"]["ca"] for o in ours]))},
        "peak_gb_max": float(max(r["mem_end"]["peak_gb"] for r in rows)),
        "triplets_full_prompt_mean": float(np.mean([r["per_bit_triplets"]["full-prompt"] for r in rows])),
    }
    for i, fp in enumerate(ours[0]["frontier"]):
        pts = [o["frontier"][i] for o in ours]
        R["ttbar"]["ours_frontier"].append({"min_hits": fp["min_hits"], "chi2ndf_max": fp["chi2ndf_max"],
                                            **{k: pooled(pts, k) for k in ("pur50", "pur75")}})
    ok = [f for f in R["ttbar"]["ours_frontier"] if f["pur50"]["fake_rate"] <= FAKE_MAX]
    R["ttbar"]["ours_operating_point"] = max(ok, key=lambda f: f["pur50"]["efficiency"]) if ok else None

OUT.write_text(json.dumps(R, indent=1))
print("wrote", OUT)
for sc, so in scen_out.items():
    for run, ro in so["runs"].items():
        a = ro["all"]["pur50"]
        extra = ro.get("efficiency_residual_denominator_pur50")
        print(f"{sc:14s} {run:13s} trip {so['triplets_mean'][run] / 1e6:8.2f} M  nodes {ro['graph_nodes_mean'] / 1e6:7.2f} M  cand "
              f"{ro['candidates_before_ambiguity_mean']:10.0f}  kept {ro['kept_mean']:7.0f}  eff {a['efficiency']:.3f} ({a['found']}/{a['denominator']})"
              f"  fake {a['fake_rate']:.3f}  ca {ro['time_s_mean']['ca']:6.1f} s"
              + (f"  | resid-den eff {extra['efficiency']:.3f} ({extra['found']}/{extra['denominator']})" if extra else ""))
for run, op in R.get("operating_point", {}).items():
    if op:
        print(f"operating point {run}: min_hits {op['min_hits']}, chi2/ndf < {op['chi2ndf_max']}")
        for sc, v in op["by_scenario"].items():
            print(f"   {sc:14s} eff50 {v['pur50']['efficiency']:.3f}  fake50 {v['pur50']['fake_rate']:.3f}  n {v['pur50']['n_candidates']}")
print("nesting counts ok:", R["nesting_counts_ok"])
if tt:
    T = R["ttbar"]
    print("ttbar ours all:", {k: round(v, 3) if isinstance(v, float) else v for k, v in T["ours_all_kept"]["pur50"].items()})
    print("ttbar ours op :", T["ours_operating_point"])
    print("ttbar ACTS sel:", T["acts_pt1_d03"]["pur50"])
    print("ttbar ACTS all:", T["acts_all"]["pur50"])
