"""P1.1 QC of the 500-event higgs_portal pu0 signal sample (data/phase1/signal_hp_pu0_n500/block_0..9).

  provenance : block 0 is byte-identical to data/phase0/w12_hp_pu0_fixed_n50 (edm4hep, HepMC); every block's yaml
               configs equal block 0's and run_metadata differs only in the seed (= 20261218 + 1000 k); SHA256SUMS
               re-verified
  gate (i)   : b-hadron production vertex - decay vertex of its PDG 36 ancestor = 0 mm (tolerance 1 um), all events
  gate (ii)  : PDG 36 decays (1,000 expected), L and Lxy against the frozen 5,000-event generator reference (KS),
               counts Lxy > 100 mm and Lxy in [30, 300] mm with Clopper-Pearson intervals
  tracks     : reconstructable charged H -> ss daughters (generator final state with a PDG 36 ancestor, |q| = 1,
               pT > 1 GeV, >= 3 tracker layers with an in-time hit), by species pi / K / p / e,mu (+ other), in
               |d0_truth| classes; and the true seeds they give (consecutive first-hit layer triples in the map)
Output: outputs/phase1/qc/signal_qc.json
Usage: python -I scripts/phase1/p1_signal_qc.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/phase0"))
from w12_stop2_gates import QS, REF_NPZ, TOL_MM, b_vs_s, cp_interval  # noqa: E402

from offset4d.layers import consecutive_triples, first_hits_by_layer  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402

SIG = ROOT / "data/phase1/signal_hp_pu0_n500"
P0 = ROOT / "data/phase0/w12_hp_pu0_fixed_n50/runs/0"
OUT = ROOT / "outputs/phase1/qc"
OUT.mkdir(parents=True, exist_ok=True)
SEED0 = 20261218
SPECIES = {211: "pi", 321: "K", 2212: "p", 11: "e_mu", 13: "e_mu"}
D0_CLASSES = (("lt3", 0, 3), ("3_30", 3, 30), ("30_100", 30, 100), ("100_300", 100, 300), ("gt300", 300, 1e9))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cols(d, names):
    z = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in names}
    return z, np.load(d / "off.npy"), np.load(d / "event_id.npy")


# ---------------------------------------------------------------- provenance
prov = {"block0_vs_phase0": {}, "blocks": {}}
for f in ("edm4hep.root", "events_signal.hepmc3", "merged_events.hepmc3"):
    prov["block0_vs_phase0"][f] = sha(SIG / "block_0" / f) == sha(P0 / f)
ref_yaml = {p.name: p.read_bytes() for p in sorted((SIG / "block_0/configs/0").glob("*.yaml"))}
ref_meta = json.loads((SIG / "block_0/configs/0/run_metadata.json").read_text())
for k in range(10):
    b = SIG / f"block_{k}"
    meta = json.loads((b / "configs/0/run_metadata.json").read_text())
    ydiff = [n for n, v in ref_yaml.items() if (b / "configs/0" / n).read_bytes() != v]
    mdiff = sorted(x for x in set(meta) | set(ref_meta) if meta.get(x) != ref_meta.get(x))
    bad = []
    for line in (b / "SHA256SUMS").read_text().splitlines():
        h, f = line.split(None, 1)
        f = f.strip().lstrip("*")
        if sha(b / f) != h:
            bad.append(f)
    prov["blocks"][k] = {"seed": meta["seed"], "seed_expected": SEED0 + 1000 * k, "events": meta["events"],
                         "sim_image": meta["sim_image"], "yaml_differs_from_block0": ydiff,
                         "run_metadata_keys_differing": mdiff, "sha256sums_files": len((b / "SHA256SUMS").read_text().splitlines()),
                         "sha256sums_bad": bad}
prov["all_ok"] = bool(all(prov["block0_vs_phase0"].values()) and all(
    v["seed"] == v["seed_expected"] and not v["yaml_differs_from_block0"] and set(v["run_metadata_keys_differing"]) <= {"seed"}
    and not v["sha256sums_bad"] and v["events"] == 50 for v in prov["blocks"].values()))
print("provenance ok:", prov["all_ok"], flush=True)

# ---------------------------------------------------------------- gates (i), (ii)
def hepmc_b_residuals(path, event_index):
    """Generator-level check: in the HepMC3 record of one event, every b-hadron (status 2) with a PDG 36 ancestor:
    |production vertex - end vertex of the PDG 36| (vertices without '@' are at the origin, HepMC3 ASCII)."""
    import re
    V, P, vin, e = {}, {}, {}, -1
    with open(path) as f:
        for line in f:
            if line.startswith("E "):
                e += 1
                if e > event_index:
                    break
                continue
            if e != event_index:
                continue
            sp = line.split()
            if line.startswith("V "):
                pos = [float(x) for x in line.split("@")[1].split()][:3] if "@" in line else [0.0, 0.0, 0.0]
                m = re.search(r"\[([^\]]*)\]", line)
                ins = [int(q) for q in m.group(1).split(",")] if m else []
                V[int(sp[1])] = (np.array(pos), ins)
                for q in ins:
                    vin[q] = int(sp[1])
            elif line.startswith("P "):
                P[int(sp[1])] = (int(sp[2]), int(sp[3]), int(sp[-1]))
    def parents(q):
        pv = P[q][0]
        return V[pv][1] if pv < 0 else [pv]
    def prod_pos(q):
        pv = P[q][0]
        if pv < 0:
            return V[pv][0]
        return V[vin[pv]][0] if pv in vin else np.zeros(3)
    out = []
    for q, (pv, pdg, st) in P.items():
        if st != 2 or not is_bhadron(np.array([pdg]))[0]:
            continue
        stack, seen, anc = list(parents(q)), set(), None
        while stack:
            u = stack.pop()
            if u in seen or u not in P:
                continue
            seen.add(u)
            if abs(P[u][1]) == 36:
                anc = u
                break
            stack.extend(parents(u))
        if anc is None or anc not in vin:
            continue
        out.append({"hepmc_id": q, "pdg": pdg, "s_id": anc,
                    "resid_mm": float(np.linalg.norm(prod_pos(q) - V[vin[anc]][0])),
                    "s_end_vertex_mm": V[vin[anc]][0].tolist(), "b_prod_vertex_mm": prod_pos(q).tolist()})
    return out


from w12_ddg4_check import is_bhadron  # noqa: E402
res_all, L, Lxy, n_s_total, per_block, exceptions = [], [], [], 0, {}, []
for k in range(10):
    rb, rs, n_s = b_vs_s(SIG / f"block_{k}/edm4hep.root")
    r = np.array([x["resid_to_s_endpoint"] for x in rb])
    res_all.append(r); n_s_total += n_s
    for x in rb:
        if x["resid_to_s_endpoint"] >= TOL_MM:
            exceptions.append({"block": k, **x})
    L += [x["L"] for x in rs]; Lxy += [x["Lxy"] for x in rs]
    per_block[k] = {"n_b": len(rb), "max_resid_mm": float(r.max()), "n_s": n_s, "n_s_with_b": len(rs)}
    print(f"block {k}: b-hadrons {len(rb)}, max residual {r.max():.2e} mm, PDG36 {n_s}, with b {len(rs)}", flush=True)
res_all = np.concatenate(res_all); L = np.array(L); Lxy = np.array(Lxy)
ref = np.load(REF_NPZ)
ksL, ksT = ks_2samp(L, ref["L"]), ks_2samp(Lxy, ref["Lxy"])
k100 = int(np.sum(Lxy > 100)); k30 = int(np.sum((Lxy >= 30) & (Lxy <= 300)))
gate_i = {"n_b_with_s_ancestor": int(len(res_all)), "median_mm": float(np.median(res_all)), "max_mm": float(res_all.max()),
          "tolerance_mm": TOL_MM, "pass": bool(res_all.max() < TOL_MM)}
exc_events = sorted({(x["block"], x["evt"]) for x in exceptions})
gen_check = []
for (k, e) in exc_events:
    hb = hepmc_b_residuals(SIG / f"block_{k}/events_signal.hepmc3", e)
    big = [h for h in hb if h["resid_mm"] >= TOL_MM]
    gen_check.append({"block": k, "event": e, "hepmc_b_hadrons": len(hb), "hepmc_b_hadrons_resid_ge_tol": big,
                      "edm4hep_resid_mm": sorted({round(x["resid_to_s_endpoint"], 9) for x in exceptions
                                                  if (x["block"], x["evt"]) == (k, e)}),
                      "hepmc_resid_mm": sorted({round(h["resid_mm"], 9) for h in big})})
gate_i["exceptions"] = exceptions
gate_i["n_exceptions"] = len(exceptions)
gate_i["n_exact_zero"] = int(np.sum(res_all == 0.0))
gate_i["generator_level_check"] = gen_check
gate_i["exceptions_present_in_generator_record"] = bool(gen_check and all(
    np.allclose(g["edm4hep_resid_mm"], g["hepmc_resid_mm"], atol=2e-6) and g["hepmc_resid_mm"] for g in gen_check))
print("gate (i) exceptions:", len(exceptions), "in", exc_events, "generator-level:",
      [(g["edm4hep_resid_mm"], g["hepmc_resid_mm"]) for g in gen_check], flush=True)
gate_ii = {"n_s_in_edm4hep": n_s_total, "n_s_with_b": int(len(L)),
           "L_q": {f"p{q}": float(np.percentile(L, q)) for q in QS}, "Lxy_q": {f"p{q}": float(np.percentile(Lxy, q)) for q in QS},
           "ref_L_q": {f"p{q}": float(np.percentile(ref["L"], q)) for q in QS},
           "ref_Lxy_q": {f"p{q}": float(np.percentile(ref["Lxy"], q)) for q in QS},
           "n_Lxy_gt100": k100, "Lxy_gt100_frac": k100 / len(Lxy), "Lxy_gt100_ci95": cp_interval(k100, len(Lxy)),
           "ref_Lxy_gt100_frac": float(np.mean(ref["Lxy"] > 100)),
           "n_Lxy_30_300": k30, "Lxy_30_300_frac": k30 / len(Lxy), "Lxy_30_300_ci95": cp_interval(k30, len(Lxy)),
           "ref_Lxy_30_300_frac": float(np.mean((ref["Lxy"] >= 30) & (ref["Lxy"] <= 300))),
           "ks_L": {"stat": float(ksL.statistic), "p": float(ksL.pvalue)},
           "ks_Lxy": {"stat": float(ksT.statistic), "p": float(ksT.pvalue)},
           "pass": bool(ksL.pvalue > 0.05 and ksT.pvalue > 0.05 and n_s_total == 1000)}
print("gate (i)", gate_i["pass"], "gate (ii)", gate_ii["pass"], f"KS p L {ksL.pvalue:.3f} Lxy {ksT.pvalue:.3f}", flush=True)

# ---------------------------------------------------------------- reconstructable daughters and true seeds
mc = np.load(ROOT / "outputs/phase1/calibration/map_cal.npz")
tmap = {tuple(int(v) for v in t) for t in mc["triples"]}
spec_names = ("pi", "K", "p", "e_mu", "other")
cnt = {s: {c: 0 for c, _, _ in D0_CLASSES} for s in spec_names}
cnt_all = {s: 0 for s in spec_names}
seeds = {s: {c: 0 for c, _, _ in D0_CLASSES} for s in spec_names}
n_daughters, n_daughters_pt1 = 0, 0
PC = ["particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "gen_status", "from36"]
for k in range(10):
    P, poff, peid = cols(SIG / f"compact/block_{k}/particles", PC)
    H, hoff, heid = cols(SIG / f"compact/block_{k}/hits", ["pid", "lid", "t"])
    assert np.array_equal(peid, heid)
    for e in range(len(peid)):
        p = {c: np.asarray(P[c][poff[e]:poff[e + 1]]) for c in PC}
        sel = (p["gen_status"] == 1) & p["from36"].astype(bool) & (np.abs(p["charge"]) > 0.5)
        hx = helix_params(p["vx"], p["vy"], p["vz"], p["px"], p["py"], p["pz"], p["charge"])
        n_daughters += int(sel.sum())
        sel &= hx["pt"] > 1.0
        n_daughters_pt1 += int(sel.sum())
        pid = np.asarray(H["pid"][hoff[e]:hoff[e + 1]]).astype(np.int64)
        lid = np.asarray(H["lid"][hoff[e]:hoff[e + 1]]).astype(np.int64)
        t = np.asarray(H["t"][hoff[e]:hoff[e + 1]]).astype(np.float64)
        dp = p["particle_id"][sel].astype(np.int64)
        hs = np.isin(pid, dp) & (t < 25.0)
        ps, ls, hh, _ = first_hits_by_layer(pid, lid, t, hs)
        u, nl = np.unique(ps, return_counts=True)
        nlay = dict(zip(u.tolist(), nl.tolist()))
        tr = consecutive_triples(ps, ls, hh)
        nseed = {}
        for row in tr:
            if (int(row[0]), int(row[1]), int(row[2])) in tmap:
                q = int(pid[row[3]])
                nseed[q] = nseed.get(q, 0) + 1
        for j in np.where(sel)[0]:
            q = int(p["particle_id"][j])
            sp = SPECIES.get(abs(int(p["pdg_id"][j])), "other")
            d0 = float(hx["abs_d0"][j])
            cls = next(c for c, lo, hi in D0_CLASSES if lo <= d0 < hi)
            if nlay.get(q, 0) >= 3:
                cnt[sp][cls] += 1; cnt_all[sp] += 1
            seeds[sp][cls] += nseed.get(q, 0)
tot = sum(cnt_all.values())
tracks = {"definition": "generator final-state charged, PDG 36 ancestor, pT > 1 GeV, >= 3 layers with an in-time own hit",
          "n_daughters_charged": n_daughters, "n_daughters_charged_pt1": n_daughters_pt1,
          "n_reconstructable": tot, "by_species": cnt_all,
          "by_species_frac": {s: v / max(tot, 1) for s, v in cnt_all.items()},
          "by_species_and_abs_d0": cnt,
          "n_reconstructable_abs_d0_le_300": tot - sum(cnt[s]["gt300"] for s in spec_names),
          "n_reconstructable_abs_d0_30_300": sum(cnt[s]["30_100"] + cnt[s]["100_300"] for s in spec_names),
          "true_seeds_in_map_by_species_and_abs_d0": seeds,
          "true_seeds_abs_d0_30_300": sum(seeds[s]["30_100"] + seeds[s]["100_300"] for s in spec_names)}
print(json.dumps({k: tracks[k] for k in ("n_reconstructable", "by_species", "n_reconstructable_abs_d0_30_300",
                                         "true_seeds_abs_d0_30_300")}), flush=True)
out = {"provenance": prov, "gate_i": gate_i, "gate_ii": gate_ii, "per_block": per_block, "tracks": tracks,
       "reference": {"arrays": str(REF_NPZ.relative_to(ROOT)), "n_s": int(len(ref["L"]))}}
(OUT / "signal_qc.json").write_text(json.dumps(out, indent=1, default=float))
np.savez(OUT / "signal_s_decays.npz", L=L, Lxy=Lxy, resid=res_all)
print("written", OUT / "signal_qc.json")
