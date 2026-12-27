"""P1.3 analysis of the production windows (data/phase1/events/sig_*.npz, tt_*.npz) -> outputs/phase1/analysis/.

Edge categories per (scenario, pipeline, acceptance), summed over the calibrated edge pairs (B, C):
  triplets            all triplets
  sup_total           triplet-supported outer edges (any inner layer)
  sup_inner4          STOP #3 quantity: supported edges with the primary inner layer, P4->S1, S1->S2, S2->S3, S3->S4
  sup_inner4_any      the same edges, any inner layer
  sup_outer_long      S4->L1, L1->L2 (any inner layer)
  sup_barrel / sup_endcap / sup_transition   by the detector codes of the edge's two hits (prereg binning.regions)
  dbl_inner / dbl_outer                      doublets
Ratios are to the prompt-acceptance S0 of the same category and pipeline (full-hit unless stated).
Seeds: true H -> ss seeds (consecutive first-hit layer triples of a daughter, triple in the map), pT_truth > 1 GeV;
  LRT acceptance |d0| <= 300, |z0| <= 500 mm (LRT bit); prompt acceptance |d0| < 3, |z0| < 200 mm (prompt bit).
  "displaced" = |d0_truth| in [30, 300] mm (prereg stop3).
Uncertainties: one event-level bootstrap (1000 resamples, seed 20261218) shared by every quantity of a sample;
  95% percentile intervals of ratios of sums.
S1 is the prereg's analytic reference row (outer timing layer only): equal to S0 by construction, not computed.
Usage: python -I scripts/phase1/p1_analysis.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.layers import (INNER4_PAIRS, INNER4_TRIPLES, LAYER_DET, LAYER_NAMES, OUTER_LONG_PAIRS,  # noqa: E402
                             region_of_pair)
from offset4d.p1event import LAYOUT_A, LAYOUT_B, MapCal  # noqa: E402
from offset4d.scenarios_p1 import CORE_A, GROUP_A, GROUP_B, K_SCAN, PIPELINES, unpack  # noqa: E402
from offset4d.stop3 import BOOT_SEED, N_BOOT, RETENTION_MIN, THRESHOLD, bootstrap_ratio, operating_point, verdict  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty bins -> NaN, reported as null
EV = ROOT / "data/phase1/events"
OUT = ROOT / "outputs/phase1/analysis"
OUT.mkdir(parents=True, exist_ok=True)
PRE = json.loads((ROOT / "configs/prereg_v3_1.json").read_text())
BIN = PRE["binning"]
D0B = np.array(BIN["abs_d0_truth_mm"], float)
RPB = np.array(BIN["r_prod_mm"], float)
PTB = np.array(BIN["pt_truth_gev"], float)
SPECIES = ["pi", "K", "p", "e_mu", "other"]
mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
P = len(mc.pairs)
REG = np.array([region_of_pair(b, c) for b, c in mc.pairs])
I4 = [mc.pairs.index(p) for p in INNER4_PAIRS]
OL = [mc.pairs.index(p) for p in OUTER_LONG_PAIRS]
I4T = [mc.tidx[t] for t in INNER4_TRIPLES]
CATS = ["triplets", "sup_total", "sup_inner4", "sup_inner4_any", "sup_outer_long", "sup_barrel", "sup_endcap",
        "sup_transition", "dbl_inner", "dbl_outer"]
SCEN = {n: ("A", LAYOUT_A) for n in GROUP_A}
SCEN.update({n: ("B", LAYOUT_B) for n in GROUP_B})
NAMES = list(GROUP_A) + list(GROUP_B)
ACCS = ("prompt", "LRT")


def cat_sums(counts):
    """(P, 5, nbits) -> (ncat, nbits)."""
    reg = lambda r: counts[REG == r, 3, :].sum(0)  # noqa: E731
    return np.stack([counts[:, 2].sum(0), counts[:, 3].sum(0), counts[I4, 4].sum(0), counts[I4, 3].sum(0),
                     counts[OL, 3].sum(0), reg("barrel"), reg("endcap"), reg("transition"),
                     counts[:, 0].sum(0), counts[:, 1].sum(0)]).astype(np.float64)


def edge_table(files):
    """E[event, scenario, pipeline, acceptance, category]."""
    E = np.zeros((len(files), len(NAMES), 2, 2, len(CATS)))
    meta = {"n_hits": [], "n_oot": [], "owner_counts": [], "t_total": [], "t_groupA": [], "t_groupB": [], "used_frac": []}
    for e, f in enumerate(files):
        z = np.load(f)
        cs = {"A": cat_sums(z["countsA"]), "B": cat_sums(z["countsB"])}
        for s, n in enumerate(NAMES):
            g, L = SCEN[n]
            for p, pipe in enumerate(PIPELINES):
                for a, acc in enumerate(ACCS):
                    E[e, s, p, a] = cs[g][:, L.bit(n, pipe, acc)]
        for k in meta:
            meta[k].append(np.asarray(z[k]).tolist())
    return E, meta


class Boot:
    """Shared event-level bootstrap: multiplicity matrix C (n_boot, n_events) from the stop3 generator."""

    def __init__(self, n):
        rng = np.random.default_rng([BOOT_SEED, 0xB007])
        self.idx = rng.integers(0, n, size=(N_BOOT, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in self.idx]).astype(np.float64)

    def ratio(self, num, den):
        """num, den: (n_events, Q) -> value (Q), lo, hi."""
        num = np.atleast_2d(np.asarray(num, np.float64).T).T; den = np.atleast_2d(np.asarray(den, np.float64).T).T
        v = num.sum(0) / np.where(den.sum(0) > 0, den.sum(0), np.nan)
        bn = self.C @ num; bd = self.C @ den
        with np.errstate(invalid="ignore", divide="ignore"):
            b = bn / np.where(bd > 0, bd, np.nan)
        return v, np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)


def rec(v, lo, hi, **kw):
    f = lambda x: None if not np.isfinite(x) else float(x)  # noqa: E731
    return {"value": f(v), "ci95": [f(lo), f(hi)], **kw}


def unpack0(words, n_bits):
    """unpack() that also accepts a window without truth seeds (5 of the 500 signal windows: no H -> ss daughter with
    pT > 1 GeV and >= 3 layers with an in-time hit)."""
    return unpack(words, n_bits) if len(words) else np.zeros((0, n_bits), bool)


# ============================================================================ load
sig_files = sorted(EV.glob("sig_[0-9][0-9][0-9].npz"))
tt_files = sorted(EV.glob("tt_[0-9][0-9][0-9].npz"))
print(f"signal windows {len(sig_files)}, ttbar windows {len(tt_files)}", flush=True)
ES, mS = edge_table(sig_files)
ET, mT = edge_table(tt_files) if tt_files else (None, None)
nS = len(sig_files)
bS = Boot(nS)

# seeds and TOF pairs
seed_ev, seed_k, seed_kin, seed_bits, pairs = [], [], [], [], []
for e, f in enumerate(sig_files):
    z = np.load(f)
    pr = z["seed_prow"]
    seed_ev.append(np.full(len(pr), e)); seed_k.append(z["seed_triple"])
    seed_kin.append(np.stack([z["d_abs_d0"][pr], np.abs(z["d_z0"][pr]), z["d_pt"][pr], z["d_r_prod"][pr],
                              z["d_species"][pr], z["d_eta"][pr]], 1) if len(pr) else np.zeros((0, 6)))
    seed_bits.append(np.concatenate([unpack0(z["seed_maskA"], 2 * LAYOUT_A.NSP), unpack0(z["seed_maskB"], 2 * LAYOUT_B.NSP)], 1))
    pp = z["pair_prow"]
    pairs.append(np.column_stack([np.full(len(pp), e), z["d_abs_d0"][pp], z["d_pt"][pp], z["pair_rc_true"], z["pair_ro_true"],
                                  z["pair_rc_meas"], z["pair_ro_meas"], z["pair_d_true"], z["pair_layers"],
                                  z["d_species"][pp]]))
seed_ev = np.concatenate(seed_ev); seed_k = np.concatenate(seed_k); seed_kin = np.concatenate(seed_kin)
seed_bits = np.concatenate(seed_bits).astype(bool); pairs = np.concatenate(pairs)
d0, z0, pt, rp, sp, eta = seed_kin.T
sp = sp.astype(int)
OFFB = 2 * LAYOUT_A.NSP


def sbit(name, pipe, acc):
    g, L = SCEN[name]
    return L.bit(name, pipe, acc) + (0 if g == "A" else OFFB)


ACC_SEL = {"LRT": (pt > 1) & (d0 <= 300) & (z0 <= 500), "prompt": (pt > 1) & (d0 < 3) & (z0 < 200)}
DISP = ACC_SEL["LRT"] & (d0 >= 30)
print(f"seeds {len(seed_ev)}: LRT acceptance {ACC_SEL['LRT'].sum()}, prompt {ACC_SEL['prompt'].sum()}, "
      f"displaced [30,300] {DISP.sum()}", flush=True)


def per_event(mask, weights=None):
    w = mask.astype(np.float64) if weights is None else np.where(mask, weights, 0.0)
    return np.bincount(seed_ev[mask] if weights is None else seed_ev, weights=None if weights is None else w,
                       minlength=nS).astype(np.float64)


def eff_sets():
    """Seed populations (name -> mask) used for efficiencies."""
    sets = {"LRT_all": ACC_SEL["LRT"], "prompt_all": ACC_SEL["prompt"], "displaced_30_300": DISP}
    for i in range(len(D0B) - 1):
        sets[f"d0_{D0B[i]:g}_{D0B[i + 1]:g}"] = ACC_SEL["LRT"] & (d0 >= D0B[i]) & (d0 < D0B[i + 1] if i < len(D0B) - 2 else d0 <= D0B[i + 1])
    for i in range(len(RPB) - 1):
        sets[f"rprod_{RPB[i]:g}_{RPB[i + 1]:g}"] = ACC_SEL["LRT"] & (rp >= RPB[i]) & (rp < RPB[i + 1])
    for i in range(len(PTB) - 1):
        sets[f"pt_{PTB[i]:g}_{PTB[i + 1]:g}"] = ACC_SEL["LRT"] & (pt >= PTB[i]) & (pt < PTB[i + 1])
    for j, s in enumerate(SPECIES[:4]):
        sets[f"species_{s}"] = ACC_SEL["LRT"] & (sp == j)
        sets[f"displaced_species_{s}"] = DISP & (sp == j)
    sets["pK"] = ACC_SEL["LRT"] & ((sp == 1) | (sp == 2))
    sets["pi"] = ACC_SEL["LRT"] & (sp == 0)
    for i in range(len(D0B) - 1):
        hi_ok = (d0 < D0B[i + 1]) if i < len(D0B) - 2 else (d0 <= D0B[i + 1])
        sets[f"pi_d0_{D0B[i]:g}_{D0B[i + 1]:g}"] = sets["pi"] & (d0 >= D0B[i]) & hi_ok
        sets[f"pK_d0_{D0B[i]:g}_{D0B[i + 1]:g}"] = sets["pK"] & (d0 >= D0B[i]) & hi_ok
    for i in range(len(RPB) - 1):
        sets[f"pi_rprod_{RPB[i]:g}_{RPB[i + 1]:g}"] = sets["pi"] & (rp >= RPB[i]) & (rp < RPB[i + 1])
        sets[f"pK_rprod_{RPB[i]:g}_{RPB[i + 1]:g}"] = sets["pK"] & (rp >= RPB[i]) & (rp < RPB[i + 1])
    return sets


SETS = eff_sets()
eff = {}
for setname, m in SETS.items():
    acc = "prompt" if setname.startswith("prompt") else "LRT"
    den = per_event(m)
    cols, keys = [], []
    for n in NAMES:
        for pipe in PIPELINES:
            cols.append(per_event(m & seed_bits[:, sbit(n, pipe, acc)])); keys.append((n, pipe))
    v, lo, hi = bS.ratio(np.stack(cols, 1), np.repeat(den[:, None], len(cols), 1))
    eff[setname] = {"n_seeds": int(m.sum()), "acceptance_bit": acc,
                    "by": {f"{n}|{pipe}": rec(v[i], lo[i], hi[i]) for i, (n, pipe) in enumerate(keys)}}

# ============================================================================ edge tables
def edge_ratios(E, boot, sample):
    """Absolute means per event and ratios to prompt S0 (same category, same pipeline)."""
    s0 = NAMES.index("S0")
    out = {}
    for s, n in enumerate(NAMES):
        for p, pipe in enumerate(PIPELINES):
            for a, acc in enumerate(ACCS):
                num = E[:, s, p, a, :]; den = E[:, s0, p, 0, :]
                v, lo, hi = boot.ratio(num, den)
                out[f"{n}|{pipe}|{acc}"] = {
                    "mean_per_event": {c: float(num[:, j].mean()) for j, c in enumerate(CATS)},
                    "ratio_to_prompt_S0": {c: rec(v[j], lo[j], hi[j]) for j, c in enumerate(CATS)}}
    return out


edges_sig = edge_ratios(ES, bS, "signal")
edges_tt = edge_ratios(ET, Boot(len(tt_files)), "ttbar") if ET is not None else None

# ============================================================================ STOP #3
cfg = PRE["stop3"]
K_LIST = [(3.0, "S3b")] + [(k, f"S3b_k{k:.1f}") for k in K_SCAN]
s0bit = sbit("S0", "full", "LRT")
STOP3_POP = (pt > 1) & (d0 >= 30) & (d0 <= 300)           # prereg stop3: |d0_truth| in [30, 300] mm, pT > 1 GeV
base_sets = {"all_map_triples": STOP3_POP, "inner4_triples": STOP3_POP & np.isin(seed_k, I4T)}
stop3 = {"definition": cfg, "populations": {}, "k_table": [], "seeds_found_by_S0": {}}
s0i = NAMES.index("S0")
num_s0 = ES[:, s0i, 0, 1, CATS.index("sup_inner4")]
for pop, m in base_sets.items():
    found = m & seed_bits[:, s0bit]
    den = per_event(found)
    stop3["seeds_found_by_S0"][pop] = {"n_true": int(m.sum()), "n_found_S0": int(found.sum())}
    ret = []
    for k, n in K_LIST:
        v, lo, hi = bS.ratio(per_event(found & seed_bits[:, sbit(n, "full", "LRT")])[:, None], den[:, None])
        ret.append((k, float(v[0]), float(lo[0]), float(hi[0])))
    stop3["populations"][pop] = {"retention": [{"k": k, "value": v, "ci95": [lo, hi]} for k, v, lo, hi in ret],
                                 "k_star": operating_point([r[0] for r in ret], [r[1] for r in ret], RETENTION_MIN)}
for k, n in K_LIST:
    s = NAMES.index(n)
    den = ES[:, s, 0, 1, CATS.index("sup_inner4")]
    br = bootstrap_ratio(num_s0, den, N_BOOT, BOOT_SEED)
    row = {"k": k, "scenario": n, "S0_over_S3b_inner4": br["value"], "ci95": br["ci95"], "boot_sd": br["boot_sd"],
           "verdict_if_operating_point": verdict(*br["ci95"]),
           "S0_over_S3b_total": float(ES[:, s0i, 0, 1, 1].sum() / ES[:, s, 0, 1, 1].sum()),
           "S0_over_S3b_inner4_residual": float(ES[:, s0i, 1, 1, 2].sum() / ES[:, s, 1, 1, 2].sum())}
    for pop in base_sets:
        r = next(x for x in stop3["populations"][pop]["retention"] if x["k"] == k)
        row[f"retention_{pop}"] = r["value"]; row[f"retention_{pop}_ci95"] = r["ci95"]
    stop3["k_table"].append(row)
kstar = stop3["populations"]["all_map_triples"]["k_star"]
stop3["primary_population"] = "all_map_triples"
stop3["k_star"] = kstar
if kstar is None:
    stop3["verdict"] = "UNDETERMINED (no k on the grid reaches 95% retention)"
else:
    r = next(x for x in stop3["k_table"] if x["k"] == kstar)
    stop3["ratio"] = r["S0_over_S3b_inner4"]; stop3["ci95"] = r["ci95"]; stop3["verdict"] = r["verdict_if_operating_point"]
k_in4 = stop3["populations"]["inner4_triples"]["k_star"]
if k_in4 is not None:
    r = next(x for x in stop3["k_table"] if x["k"] == k_in4)
    stop3["sensitivity_inner4_population"] = {"k_star": k_in4, "ratio": r["S0_over_S3b_inner4"], "ci95": r["ci95"],
                                              "verdict": r["verdict_if_operating_point"]}
stop3["threshold"] = THRESHOLD
print("STOP #3:", stop3["k_star"], stop3.get("ratio"), stop3.get("ci95"), stop3["verdict"], flush=True)

# ============================================================================ S6
s6 = {}
for base, grp in (("S3b", GROUP_A), ("S5", GROUP_B)):
    rows = []
    for n in [base] + [x for x in grp if x.startswith(f"S6_{base}_")]:
        s = NAMES.index(n); sb = NAMES.index(base)
        e_disp = eff["displaced_30_300"]["by"][f"{n}|full"]; e_all = eff["LRT_all"]["by"][f"{n}|full"]
        v, lo, hi = bS.ratio(ES[:, s, 0, 1, :], ES[:, s0i, 0, 0, :])           # relative to prompt S0
        vb, lob, hib = bS.ratio(ES[:, s, 0, 1, :], ES[:, sb, 0, 1, :])         # relative to the base scenario
        rows.append({"scenario": n, "eff_displaced": e_disp, "eff_LRT_all": e_all,
                     "sup_total_rel_promptS0": rec(v[1], lo[1], hi[1]), "sup_inner4_rel_promptS0": rec(v[2], lo[2], hi[2]),
                     "sup_total_rel_base": rec(vb[1], lob[1], hib[1]), "sup_inner4_rel_base": rec(vb[2], lob[2], hib[2]),
                     "eff_species": {s_: eff[f"species_{s_}"]["by"][f"{n}|full"] for s_ in SPECIES[:4]},
                     "eff_displaced_species": {s_: eff[f"displaced_species_{s_}"]["by"][f"{n}|full"] for s_ in SPECIES[:4]}})
    s6[base] = rows

# ============================================================================ TOF bias (true H -> ss daughters)
pe = pairs[:, 0].astype(int); pd0 = pairs[:, 1]; ppt = pairs[:, 2]
rc_t, ro_t, rc_m, ro_m, dist = pairs[:, 3], pairs[:, 4], pairs[:, 5], pairs[:, 6], pairs[:, 7]
la, lb = pairs[:, 8].astype(int), pairs[:, 9].astype(int)
pixpix = np.isin(LAYER_DET[la], (0, 1, 2)) & np.isin(LAYER_DET[lb], (0, 1, 2))
SIG_PIX = 0.05
def pfail(r, sig=SIG_PIX):
    s = np.sqrt(2.0) * sig
    return norm.cdf(-3.0 - r / s) + norm.sf(3.0 - r / s)
tof = {"definition": "consecutive first-hit pairs of true H -> ss daughters (pT > 1 GeV), true hit times; chord: "
                     "dt - |x_j - x_i|/c; IP-referenced: dt - (|x_j| - |x_i|)/c; p_fail: two-sided |r + N(0, sqrt2 sigma)| "
                     "> 3 sqrt2 sigma with sigma = 50 ps, pixel-pixel pairs",
       "bins_prereg": [], "bins_fine": []}
FINE = np.array([0, 1, 3, 10, 30, 60, 100, 200, 300])
rng = np.random.default_rng([BOOT_SEED, 0x70F])
for tag, edges in (("bins_prereg", D0B), ("bins_fine", FINE)):
    for i in range(len(edges) - 1):
        m = (ppt > 1) & (pd0 >= edges[i]) & ((pd0 < edges[i + 1]) if i < len(edges) - 2 else (pd0 <= edges[i + 1]))
        row = {"d0_lo": float(edges[i]), "d0_hi": float(edges[i + 1]), "n_pairs": int(m.sum()), "n_pixpix": int((m & pixpix).sum())}
        for nm, r in (("chord_true", rc_t), ("ip_true", ro_t), ("chord_meas", rc_m), ("ip_meas", ro_m)):
            if m.sum() == 0:
                continue
            x = 1e3 * r[m]
            ev = pe[m]
            # median and its event-level bootstrap with one rule (lower weighted median), 1000 resamples
            o = np.argsort(x); xs = x[o]; evs = ev[o]
            med = float(xs[np.searchsorted(np.arange(1, len(xs) + 1), 0.5 * len(xs))])
            meds = []
            for c0 in range(0, N_BOOT, 100):
                Wt = bS.C[c0:c0 + 100][:, evs]
                cw = np.cumsum(Wt, 1)
                j = np.array([np.searchsorted(cw[i], 0.5 * cw[i, -1]) for i in range(len(cw))])
                meds += [xs[min(jj, len(xs) - 1)] if cw[i, -1] > 0 else np.nan for i, jj in enumerate(j)]
            row[nm] = {"median_ps": med, "median_ci95": [float(np.nanpercentile(meds, 2.5)), float(np.nanpercentile(meds, 97.5))],
                       "p16_ps": float(np.percentile(x, 16)), "p84_ps": float(np.percentile(x, 84)), "mean_ps": float(x.mean())}
        mp = m & pixpix
        if mp.sum():
            v, lo, hi = bS.ratio(np.stack([np.bincount(pe[mp], weights=pfail(rc_t[mp]), minlength=nS),
                                           np.bincount(pe[mp], weights=pfail(ro_t[mp]), minlength=nS)], 1),
                                 np.repeat(np.bincount(pe[mp], minlength=nS)[:, None].astype(float), 2, 1))
            row["pfail_pixpix_chord"] = rec(v[0], lo[0], hi[0]); row["pfail_pixpix_ip"] = rec(v[1], lo[1], hi[1])
        tof[tag].append(row)

# ============================================================================ write
sample = {"signal_windows": nS, "ttbar_windows": len(tt_files),
          "signal_hits_per_window": float(np.mean(mS["n_hits"])), "signal_oot_frac": float(np.sum(mS["n_oot"]) / np.sum(mS["n_hits"])),
          "signal_used_frac": float(np.mean(mS["used_frac"])),
          "signal_wall_s_per_window": float(np.mean(mS["t_total"])),
          "ttbar_hits_per_window": float(np.mean(mT["n_hits"])) if mT else None,
          "ttbar_wall_s_per_window": float(np.mean(mT["t_total"])) if mT else None,
          "n_seeds": int(len(seed_ev)), "n_seeds_LRT": int(ACC_SEL["LRT"].sum()), "n_seeds_prompt": int(ACC_SEL["prompt"].sum()),
          "n_seeds_displaced": int(DISP.sum()), "n_tof_pairs": int(len(pairs)),
          "n_daughter_tracks_with_seed": int(len(np.unique(seed_ev * 100000 + np.concatenate([np.load(f)["seed_prow"] for f in sig_files]))))}
res = {"sample": sample, "categories": CATS, "scenarios": NAMES, "core_scenarios": ["S0", "S1"] + CORE_A[1:7] + ["S4", "S5", "S5_center"],
       "S1": "analytic reference row (prereg): outer timing layer only, no inner pattern-recognition effect -> equal to S0",
       "edges_signal": edges_sig, "edges_ttbar": edges_tt, "efficiency": eff, "stop3": stop3, "s6": s6, "tof": tof,
       "bootstrap": {"resamples": N_BOOT, "level": "event", "seed": BOOT_SEED, "ci": "percentile 95%"}}
(OUT / "analysis.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(OUT / "per_event_edges.npz", ES=ES, ET=ET if ET is not None else np.zeros(0), names=np.array(NAMES), cats=np.array(CATS))
print("wrote", OUT / "analysis.json")
