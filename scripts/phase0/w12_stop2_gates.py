"""W1.2 step 4: STOP #2 gates on the repaired higgs_portal pu0 sample (v3.2 section IV, frozen in prereg_v3_1.json).

  (i)   b-hadron production vertices coincide with the decay vertex of their PDG 36 ancestor (0.0 mm within float
        tolerance; tolerance used: 1 um), over every b-hadron (generatorStatus 2) that descends from a PDG 36.
  (ii)  the PDG 36 decay vertex reconstructed from the production points of its b-hadrons (median point per PDG 36;
        L and Lxy measured from the PDG 36 production vertex) matches the frozen 5,000-event generator reference
        outputs/phase0/w12/genonly_s_decay_n5000.json: quantiles and Lxy > 100 mm fraction reported, two-sample KS
        p > 0.05 on L and on Lxy (reference sample: the byte-identical rerun with raw arrays, *_rerun_arrays.npz).
  (iii) generator final-state charged particles (pT > 1 GeV, |eta| < 1, >= 1 tracker SimHit): the fraction whose first
        barrel hit is on pixel layer 1 is significantly below 93% (95% Clopper-Pearson upper bound < 0.93).
Also: the same numbers on the unfixed 10-event run (before / after) and a same-event check (the fixed run's first 10
events carry the same generator record as the unfixed run: same seed).
Usage: python -I scripts/phase0/w12_stop2_gates.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import uproot
from scipy.stats import beta, ks_2samp

ROOT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from w12_ddg4_check import first_hit_edm4hep, hepmc_part, is_bhadron  # noqa: E402

FIX = ROOT / "data/phase0/w12_hp_pu0_fixed_n50/runs/0"
UNF = ROOT / "data/phase0/w12_hp_pu0_unfixed_n10/runs/0"
REF_JSON = ROOT / "outputs/phase0/w12/genonly_s_decay_n5000.json"
REF_NPZ = ROOT / "outputs/phase0/w12/genonly_s_decay_n5000_rerun_arrays.npz"
REF_RERUN_JSON = ROOT / "outputs/phase0/w12/genonly_s_decay_n5000_rerun_arrays.json"
TOL_MM = 1e-3
QS = (10, 25, 50, 75, 90)


def cp_interval(k, n, cl=0.95):
    a = (1 - cl) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def b_vs_s(path):
    """Per b-hadron with a PDG 36 ancestor: residual to that ancestor's endpoint; per PDG 36: decay vertex from its
    b-hadrons' production points.  Also every b-hadron's transverse distance from the PDG 36 production vertex."""
    t = uproot.open(str(path))["events"]
    br = ["PDG", "generatorStatus", "vertex.x", "vertex.y", "vertex.z", "endpoint.x", "endpoint.y", "endpoint.z",
          "parents_begin", "parents_end"]
    A = t.arrays([f"MCParticles/MCParticles.{b}" for b in br] + ["_MCParticles_parents/_MCParticles_parents.index"],
                 library="np")
    g = lambda b: A[f"MCParticles/MCParticles.{b}"]
    par = A["_MCParticles_parents/_MCParticles_parents.index"]
    rec_b, rec_s, n_s = [], [], 0
    for e in range(len(par)):
        pdg, gs = g("PDG")[e], g("generatorStatus")[e]
        V = np.stack([g("vertex.x")[e], g("vertex.y")[e], g("vertex.z")[e]], 1)
        E = np.stack([g("endpoint.x")[e], g("endpoint.y")[e], g("endpoint.z")[e]], 1)
        pb, pe, pi = g("parents_begin")[e], g("parents_end")[e], par[e]
        n_s += int(np.sum(np.abs(pdg) == 36))
        per_s = {}
        for k in np.where((gs == 2) & is_bhadron(pdg))[0]:
            stack, seen, anc = list(pi[pb[k]:pe[k]]), set(), None
            while stack:
                u = int(stack.pop())
                if u in seen:
                    continue
                seen.add(u)
                if abs(pdg[u]) == 36:
                    anc = u
                    break
                stack.extend(pi[pb[u]:pe[u]].tolist())
            if anc is None:
                continue
            res = float(np.linalg.norm(V[k] - E[anc]))
            rxy = float(np.hypot(*(V[k] - V[anc])[:2]))
            rec_b.append({"evt": e, "pdg": int(pdg[k]), "resid_to_s_endpoint": res, "rxy_from_s_prod": rxy,
                          "r_from_s_prod": float(np.linalg.norm(V[k] - V[anc]))})
            per_s.setdefault(anc, []).append(V[k])
        for a, vs in per_s.items():
            v = np.median(np.array(vs), axis=0)
            d = v - V[a]
            rec_s.append({"evt": e, "L": float(np.linalg.norm(d)), "Lxy": float(np.hypot(d[0], d[1])), "n_b": len(vs),
                          "L_true_endpoint": float(np.linalg.norm(E[a] - V[a]))})
    return rec_b, rec_s, n_s


def gates(run0):
    rb, rs, n_s = b_vs_s(run0 / "edm4hep.root")
    res = np.array([r["resid_to_s_endpoint"] for r in rb])
    gi = {"n_b_with_s_ancestor": len(rb), "median_mm": float(np.median(res)), "max_mm": float(res.max()),
          "frac_within_tol": float(np.mean(res < TOL_MM)), "tolerance_mm": TOL_MM, "pass": bool(res.max() < TOL_MM)}
    ref = np.load(REF_NPZ)
    L, Lxy = np.array([r["L"] for r in rs]), np.array([r["Lxy"] for r in rs])
    ksL, ksT = ks_2samp(L, ref["L"]), ks_2samp(Lxy, ref["Lxy"])
    k100 = int(np.sum(Lxy > 100))
    gii = {"n_s_in_edm4hep": n_s, "n_s_with_b": len(rs),
           "L_q": {f"p{q}": float(np.percentile(L, q)) for q in QS},
           "Lxy_q": {f"p{q}": float(np.percentile(Lxy, q)) for q in QS},
           "ref_L_q": {f"p{q}": float(np.percentile(ref["L"], q)) for q in QS},
           "ref_Lxy_q": {f"p{q}": float(np.percentile(ref["Lxy"], q)) for q in QS},
           "Lxy_gt100_frac": k100 / len(Lxy), "Lxy_gt100_ci95": cp_interval(k100, len(Lxy)),
           "ref_Lxy_gt100_frac": float(np.mean(ref["Lxy"] > 100)),
           "ks_L": {"stat": float(ksL.statistic), "p": float(ksL.pvalue)},
           "ks_Lxy": {"stat": float(ksT.statistic), "p": float(ksT.pvalue)},
           "pass": bool(ksL.pvalue > 0.05 and ksT.pvalue > 0.05)}
    fh = first_hit_edm4hep(run0 / "edm4hep.root")
    k1 = fh["first_hit_counts"]["P1"]
    lo, hi = cp_interval(k1, fh["n"])
    giii = {"n": fh["n"], "first_hit_frac": fh["first_hit_frac"], "first_hit_counts": fh["first_hit_counts"],
            "P1_frac": k1 / fh["n"], "P1_ci95": (lo, hi), "pass": bool(hi < 0.93), "r_prod_q": fh["r_prod_q"]}
    return gi, gii, giii, rb, rs


def main():
    out = {}
    # reference provenance: the rerun with arrays must reproduce the frozen JSON byte for byte
    same = REF_JSON.read_bytes() == REF_RERUN_JSON.read_bytes()
    out["reference"] = {"frozen_json": str(REF_JSON.relative_to(ROOT)), "sha256": hashlib.sha256(REF_JSON.read_bytes()).hexdigest(),
                        "arrays": str(REF_NPZ.relative_to(ROOT)), "rerun_json_byte_identical": same}
    assert same, "reference rerun differs from the frozen JSON"
    for tag, run0 in (("fixed_n50", FIX), ("unfixed_n10", UNF)):
        gi, gii, giii, rb, rs = gates(run0)
        out[tag] = {"gate_i": gi, "gate_ii": gii, "gate_iii": giii, "b_records": rb, "s_records": rs}
    # same-event check: generator records of events 0..9
    hf, _ = hepmc_part(FIX / "events_signal.hepmc3")
    hu, _ = hepmc_part(UNF / "events_signal.hepmc3")
    sf = sorted(round(r["L_true_endpoint"], 6) for r in out["fixed_n50"]["s_records"] if r["evt"] < 10)
    su = sorted(round(r["L_true_endpoint"], 6) for r in out["unfixed_n10"]["s_records"])
    out["same_events_0_9"] = {"s_decay_lengths_identical": sf == su, "n": len(sf),
                              "hepmc_fixed_n_s": hf["n_s"], "hepmc_unfixed_n_s": hu["n_s"]}
    F = out["fixed_n50"]
    summary = {"gate_i": F["gate_i"]["pass"], "gate_ii": F["gate_ii"]["pass"], "gate_iii": F["gate_iii"]["pass"]}
    summary["STOP2"] = "PASS" if all(summary.values()) else "FAIL"
    gfile = {"gate_i": F["gate_i"], "gate_ii": F["gate_ii"], "gate_iii": F["gate_iii"], "summary": summary,
             "unfixed_n10": {k: out["unfixed_n10"][k] for k in ("gate_i", "gate_ii", "gate_iii")},
             "reference": out["reference"], "same_events_0_9": out["same_events_0_9"],
             "hepmc_fixed": hf}
    (ROOT / "outputs/phase0/w12/w12_fixed_n50_gates.json").write_text(json.dumps(gfile, indent=1, default=float))
    (ROOT / "outputs/phase0/w12/w12_stop2_records.json").write_text(json.dumps(
        {t: {"b_records": out[t]["b_records"], "s_records": out[t]["s_records"]} for t in ("fixed_n50", "unfixed_n10")}, default=float))
    for tag in ("unfixed_n10", "fixed_n50"):
        g = out[tag]
        print(f"\n===== {tag}")
        print("(i)   b-hadrons with PDG 36 ancestor: n %d, residual to PDG 36 decay point median %.3g mm, max %.3g mm, "
              "within 1 um %.3f -> %s" % (g["gate_i"]["n_b_with_s_ancestor"], g["gate_i"]["median_mm"], g["gate_i"]["max_mm"],
                                          g["gate_i"]["frac_within_tol"], "PASS" if g["gate_i"]["pass"] else "FAIL"))
        ii = g["gate_ii"]
        print("(ii)  PDG 36 decays with b-hadrons: %d of %d" % (ii["n_s_with_b"], ii["n_s_in_edm4hep"]))
        print("      L   quantiles %s   reference %s" % ({k: round(v, 1) for k, v in ii["L_q"].items()}, {k: round(v, 1) for k, v in ii["ref_L_q"].items()}))
        print("      Lxy quantiles %s   reference %s" % ({k: round(v, 1) for k, v in ii["Lxy_q"].items()}, {k: round(v, 1) for k, v in ii["ref_Lxy_q"].items()}))
        print("      Lxy > 100 mm: %.3f (95%% CI %.3f-%.3f), reference %.3f;  KS L p = %.3g, KS Lxy p = %.3g -> %s" % (
            ii["Lxy_gt100_frac"], *ii["Lxy_gt100_ci95"], ii["ref_Lxy_gt100_frac"], ii["ks_L"]["p"], ii["ks_Lxy"]["p"], "PASS" if ii["pass"] else "FAIL"))
        iii = g["gate_iii"]
        print("(iii) first barrel hit, n = %d: %s" % (iii["n"], {k: f"{100*v:.1f}%" for k, v in iii["first_hit_frac"].items()}))
        print("      pixel L1 %.1f%% (95%% CI %.1f-%.1f%%) -> %s" % (100 * iii["P1_frac"], 100 * iii["P1_ci95"][0], 100 * iii["P1_ci95"][1],
                                                                    "PASS" if iii["pass"] else "FAIL"))
    print("\nsame generator events 0-9 in both runs:", out["same_events_0_9"])
    print("reference:", out["reference"])
    print("STOP #2 on the repaired 50-event sample:", summary)


if __name__ == "__main__":
    main()
