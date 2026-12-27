"""Inputs of the reworked Phase 1 figures (round-4 audit, P1-1 ... P1-4), from the stored windows only:
data/phase1/events/sig_*.npz (500 production windows) and data/phase1/controls/sig_*.npz (control windows).
Nothing of Phase 1 is rerun.  Bootstrap = the Phase 1 event-level bootstrap (1000 resamples, [20261218, 0xB007]).

  P1-1  ratios to prompt S0 (same category, full-hit, LRT acceptance) of the time-gate control scenarios
  P1-2  seed-level efficiency per species (pi, K, p) vs |d0_truth| and r_prod for S0 ... S5, S5_center, S5 sym
  P1-3  S6 variants and the recalibrated / flagged controls relative to their base scenario (edges ratio, efficiency
        difference in pp on the same windows)
  P1-4  chord vs IP-referenced residuals in |d0| bins with the last two bins merged; tails; pixel-pixel rejection for
        the symmetric window and the project's asymmetric window (beta_min = 0.8)
Writes outputs/phase1/addendum/figures_v2_data.json.
Usage: python -I scripts/phase1/p1_figures_v2_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.constants import C_MM_PER_NS  # noqa: E402
from offset4d.controls import LAYOUT_CA, LAYOUT_CB  # noqa: E402
from offset4d.layers import INNER4_PAIRS, LAYER_DET, OUTER_LONG_PAIRS  # noqa: E402
from offset4d.p1event import LAYOUT_A, LAYOUT_B, MapCal  # noqa: E402
from offset4d.scenarios_p1 import GROUP_A, unpack  # noqa: E402
from offset4d.stop3 import BOOT_SEED, N_BOOT  # noqa: E402

EV = ROOT / "data/phase1/events"
CT = ROOT / "data/phase1/controls"
OUT = ROOT / "outputs/phase1/addendum/figures_v2_data.json"
PRE = json.loads((ROOT / "configs/prereg_v3_1.json").read_text())
D0B = np.array(PRE["binning"]["abs_d0_truth_mm"], float)
RPB = np.array(PRE["binning"]["r_prod_mm"], float)
mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
I4 = [mc.pairs.index(p) for p in INNER4_PAIRS]
OL = [mc.pairs.index(p) for p in OUTER_LONG_PAIRS]
SPECIES = {"pi": 0, "K": 1, "p": 2}
EFF_SCEN = ["S0", "S2_50", "S3b", "S4", "S5_center", "S5", "S6_S5_sym", "S6_S3b_sym"]
S6_SUFFIX = ["tail200", "tail500", "jit20", "jit50", "dead1", "dead5", "win1", "win2", "win5", "sym"]
GATES = ["S0_gate", "P50_gate", "S3b_gate", "S0_hw2"]
CTRL_REL = {"S3b": ["S3b_t5x", "S3b_t5x_flag", "S0_dead1", "S0_dead5"],
            "S5": ["S5_jit50", "S5_jit50_recal", "S5_tail500", "S5_tail500_flag", "S5_t5x", "S5_t5x_flag"]}
TOF_BINS = np.array([0, 1, 3, 10, 30, 60, 100, 300], float)   # Phase 1 fine bins with 100-200 and 200-300 merged
SIG_PIX, K, BETA_MIN = 0.05, 3.0, 0.8


class Boot:   # = scripts/phase1/p1_analysis.py
    def __init__(self, n):
        rng = np.random.default_rng([BOOT_SEED, 0xB007])
        self.C = np.stack([np.bincount(r, minlength=n) for r in rng.integers(0, n, size=(N_BOOT, n))]).astype(np.float64)

    def ratio(self, num, den):
        num = np.asarray(num, np.float64); den = np.asarray(den, np.float64)
        if den.sum() == 0:
            return None
        b = (self.C @ num) / np.where(self.C @ den > 0, self.C @ den, np.nan)
        return [float(num.sum() / den.sum()), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]


def bitP(name, pipe="full", acc="LRT"):
    return (LAYOUT_A.bit(name, pipe, acc), "A") if name in GROUP_A else (LAYOUT_B.bit(name, pipe, acc), "B")


def bitC(name, pipe="full", acc="LRT"):
    return (LAYOUT_CA.bit(name, pipe, acc), "A") if name in LAYOUT_CA.names else (LAYOUT_CB.bit(name, pipe, acc), "B")


def cats(cA, cB, bit):
    """(sup_inner4 primary, sup_outer_long any, sup_total any) of one window."""
    c = cA if bit[1] == "A" else cB
    b = bit[0]
    return np.array([c[I4, 4, b].sum(), c[OL, 3, b].sum(), c[:, 3, b].sum()], np.float64)


# ------------------------------------------------------------------------------------------------ production windows
files = sorted(EV.glob("sig_[0-9][0-9][0-9].npz"))
assert len(files) == 500
nS = len(files)
bS = Boot(nS)
prod_names = sorted(set(EFF_SCEN + [f"S6_{b}_{s}" for b in ("S3b", "S5") for s in S6_SUFFIX] + ["S3b", "S5"]))
EDG = {n: np.zeros((nS, 3)) for n in prod_names}
seed = {"ev": [], "d0": [], "z0": [], "pt": [], "rp": [], "sp": [], "bits": {n: [] for n in prod_names}}
pairs = []
for e, f in enumerate(files):
    z = np.load(f)
    cA, cB = z["countsA"], z["countsB"]
    for n in prod_names:
        EDG[n][e] = cats(cA, cB, bitP(n))
    pr = z["seed_prow"]
    if len(pr):
        uA = unpack(z["seed_maskA"], 2 * LAYOUT_A.NSP); uB = unpack(z["seed_maskB"], 2 * LAYOUT_B.NSP)
        seed["ev"].append(np.full(len(pr), e))
        seed["d0"].append(z["d_abs_d0"][pr]); seed["z0"].append(np.abs(z["d_z0"][pr])); seed["pt"].append(z["d_pt"][pr])
        seed["rp"].append(z["d_r_prod"][pr]); seed["sp"].append(z["d_species"][pr])
        for n in prod_names:
            b, g = bitP(n)
            seed["bits"][n].append((uA if g == "A" else uB)[:, b])
    pp = z["pair_prow"]
    if len(pp):
        pairs.append(np.column_stack([np.full(len(pp), e), z["d_abs_d0"][pp], z["d_pt"][pp], z["pair_rc_true"], z["pair_ro_true"],
                                      z["pair_d_true"], z["pair_layers"]]))
EDG_PROMPT = np.zeros((nS, 3))
for e, f in enumerate(files):
    z = np.load(f)
    EDG_PROMPT[e] = cats(z["countsA"], z["countsB"], bitP("S0", acc="prompt"))
for k in ("ev", "d0", "z0", "pt", "rp", "sp"):
    seed[k] = np.concatenate(seed[k])
for n in prod_names:
    seed["bits"][n] = np.concatenate(seed["bits"][n]).astype(bool)
ev = seed["ev"].astype(int)
LRT = (seed["pt"] > 1) & (seed["d0"] <= 300) & (seed["z0"] <= 500)
DISP = LRT & (seed["d0"] >= 30)
print(f"500 windows: seeds {len(ev)}, LRT {LRT.sum()}, displaced {DISP.sum()}, TOF pairs {sum(len(p) for p in pairs)}", flush=True)


def per_ev(mask, n=nS, evv=ev):
    return np.bincount(evv[mask], minlength=n).astype(np.float64)


R = {"sample": {"signal_windows": nS, "bootstrap": "event level, 1000 resamples, [20261218, 0xB007], 95% percentile"}}

# ---------------------------------------------------------------------------------------- P1-1 production (check)
R["P1_1_production"] = {n: {c: bS.ratio(EDG[n][:, i], EDG_PROMPT[:, i]) for i, c in enumerate(("sup_inner4", "sup_outer_long", "sup_total"))}
                        for n in ("S0", "S2_50", "S3b", "S4", "S5_center", "S5")}

# ------------------------------------------------------------------------------------------------------ P1-2
eff = {}
for spn, code in SPECIES.items():
    for var, edges, x in (("d0", D0B, seed["d0"]), ("rprod", RPB, seed["rp"])):
        rows = []
        for i in range(len(edges) - 1):
            last = i == len(edges) - 2
            m = LRT & (seed["sp"] == code) & (x >= edges[i]) & ((x <= edges[i + 1]) if (last and var == "d0") else (x < edges[i + 1]))
            den = per_ev(m)
            row = {"lo": float(edges[i]), "hi": float(edges[i + 1]), "n_seeds": int(m.sum()),
                   "n_windows": int((den > 0).sum())}
            for n in EFF_SCEN:
                row[n] = bS.ratio(per_ev(m & seed["bits"][n]), den) if m.sum() else None
            rows.append(row)
        eff[f"{spn}_{var}"] = rows
R["P1_2_eff_species"] = eff

# ------------------------------------------------------------------------------------------------------ P1-3
s6 = {}
for base in ("S3b", "S5"):
    den = per_ev(DISP)
    fb = per_ev(DISP & seed["bits"][base])
    rows = []
    for n in [base] + [f"S6_{base}_{s}" for s in S6_SUFFIX]:
        fx = per_ev(DISP & seed["bits"][n])
        d = bS.ratio(fx - fb, den)
        rows.append({"scenario": n, "windows": "production 500",
                     "edges_rel_base": bS.ratio(EDG[n][:, 2], EDG[base][:, 2]),
                     "eff_displaced": bS.ratio(fx, den),
                     "d_eff_pp": None if d is None else [100 * v for v in d]})
    s6[base] = rows

# controls: relative to the base on the same windows
cfiles = sorted(CT.glob("sig_[0-9][0-9][0-9].npz"))
R["controls_windows"] = [int(f.stem[4:]) for f in cfiles]
if cfiles:
    gs = [int(f.stem[4:]) for f in cfiles]
    nC = len(gs)
    bC = Boot(nC)
    cn = LAYOUT_CA.names + LAYOUT_CB.names
    CE = {n: np.zeros((nC, 3)) for n in cn}
    CP = np.zeros((nC, 3))
    cs = {"ev": [], "disp": [], "bits": {n: [] for n in cn}}
    for i, (f, g) in enumerate(zip(cfiles, gs)):
        c = np.load(f)
        assert bool(np.all(c["check_ok"])), f
        for n in cn:
            CE[n][i] = cats(c["countsCA"], c["countsCB"], bitC(n))
        CP[i] = cats(c["countsCA"], c["countsCB"], bitC("S0", acc="prompt"))
        if len(c["seed_triple"]):
            m = ev == g
            assert m.sum() == len(c["seed_triple"]), (g, m.sum(), len(c["seed_triple"]))
            uA = unpack(c["seed_maskCA"], 2 * LAYOUT_CA.NSP); uB = unpack(c["seed_maskCB"], 2 * LAYOUT_CB.NSP)
            cs["ev"].append(np.full(m.sum(), i)); cs["disp"].append(DISP[m])
            for n in cn:
                b, grp = bitC(n)
                cs["bits"][n].append((uA if grp == "A" else uB)[:, b])
    cev = np.concatenate(cs["ev"]).astype(int); cdisp = np.concatenate(cs["disp"])
    cb = {n: np.concatenate(v).astype(bool) for n, v in cs["bits"].items()}
    R["P1_1_gates"] = {n: {c: bC.ratio(CE[n][:, j], CP[:, j]) for j, c in enumerate(("sup_inner4", "sup_outer_long", "sup_total"))}
                       for n in ["S0", "S3b"] + GATES}
    ctl = {}
    for base, names in CTRL_REL.items():
        rows = []
        for n in names:
            rb = "S0" if n.startswith("S0_dead") else base
            den = per_ev(cdisp, nC, cev)
            fb = per_ev(cdisp & cb[rb], nC, cev); fx = per_ev(cdisp & cb[n], nC, cev)
            d = bC.ratio(fx - fb, den)
            rows.append({"scenario": n, "relative_to": rb, "windows": f"controls {nC}",
                         "edges_rel_base": bC.ratio(CE[n][:, 2], CE[rb][:, 2]),
                         "eff_displaced": bC.ratio(fx, den), "d_eff_pp": None if d is None else [100 * v for v in d]})
        ctl[base] = rows
    R["P1_3_controls"] = ctl
    R["controls_n_displaced_seeds"] = int(cdisp.sum())
R["P1_3_production"] = s6

# ------------------------------------------------------------------------------------------------------ P1-4
P = np.concatenate(pairs)
pe = P[:, 0].astype(int); pd0, ppt, rc, ro, dist = P[:, 1], P[:, 2], P[:, 3], P[:, 4], P[:, 5]
la, lb = P[:, 6].astype(int), P[:, 7].astype(int)
pixpix = np.isin(LAYER_DET[la], (0, 1, 2)) & np.isin(LAYER_DET[lb], (0, 1, 2))
s = np.sqrt(2.0) * SIG_PIX
slack = (1.0 / BETA_MIN - 1.0) * dist / C_MM_PER_NS


def pfail(r, sl):
    """sl: upper-edge slack (ns), 0 for the symmetric window."""
    return norm.cdf((-K * s - r) / s) + norm.sf((K * s + sl - r) / s)


def wmedian_boot(x, evs):
    o = np.argsort(x); xs = x[o]; e_ = evs[o]
    med = float(xs[np.searchsorted(np.arange(1, len(xs) + 1), 0.5 * len(xs))])
    meds = []
    for c0 in range(0, N_BOOT, 100):
        cw = np.cumsum(bS.C[c0:c0 + 100][:, e_], 1)
        for i in range(len(cw)):
            j = np.searchsorted(cw[i], 0.5 * cw[i, -1])
            meds.append(xs[min(j, len(xs) - 1)] if cw[i, -1] > 0 else np.nan)
    return med, [float(np.nanpercentile(meds, 2.5)), float(np.nanpercentile(meds, 97.5))]


tof = []
for i in range(len(TOF_BINS) - 1):
    last = i == len(TOF_BINS) - 2
    m = (ppt > 1) & (pd0 >= TOF_BINS[i]) & ((pd0 <= TOF_BINS[i + 1]) if last else (pd0 < TOF_BINS[i + 1]))
    row = {"d0_lo": float(TOF_BINS[i]), "d0_hi": float(TOF_BINS[i + 1]), "n_pairs": int(m.sum()), "n_pixpix": int((m & pixpix).sum())}
    for nm, r in (("chord", rc), ("ip", ro)):
        x = 1e3 * r[m]
        med, ci = wmedian_boot(x, pe[m])
        row[nm] = {"median_ps": med, "median_ci95": ci, "p16_ps": float(np.percentile(x, 16)), "p84_ps": float(np.percentile(x, 84)),
                   "p95_ps": float(np.percentile(x, 95)), "p99_ps": float(np.percentile(x, 99)),
                   "frac_above_100ps": bS.ratio(np.bincount(pe[m], weights=(x > 100).astype(float), minlength=nS),
                                                np.bincount(pe[m], minlength=nS).astype(float))}
        mp = m & pixpix
        if mp.sum():
            dd = np.bincount(pe[mp], minlength=nS).astype(float)
            for wn, sl in (("sym", 0.0), ("asym", slack[mp])):
                row[nm][f"pfail_pixpix_{wn}"] = bS.ratio(np.bincount(pe[mp], weights=pfail(r[mp], sl), minlength=nS), dd)
    tof.append(row)
R["P1_4_tof"] = {"bins": tof, "definition": "consecutive first-hit pairs of true H -> ss daughters (pT > 1 GeV), true hit times; "
                 "chord r = dt - |x_j - x_i|/c (the Phase 1 pair test); IP-referenced r = dt - (|x_j| - |x_i|)/c (convention of the "
                 "closed, unmerged acts-project/acts#5610); p_fail for pixel-pixel pairs at sigma = 50 ps, k = 3: symmetric window "
                 "|r + N(0, sqrt2 sigma)| <= 3 sqrt2 sigma, asymmetric (project default, beta_min = 0.8): -3 sqrt2 sigma <= r + N <= "
                 "3 sqrt2 sigma + 0.25 d/c with d the chord length"}

OUT.write_text(json.dumps(R, indent=1))
print("wrote", OUT)
for k, v in R["P1_1_production"].items():
    print(k, {c: round(x[0], 2) for c, x in v.items()})
if "P1_1_gates" in R:
    for k, v in R["P1_1_gates"].items():
        print("gate", k, {c: (round(x[0], 2) if x else None) for c, x in v.items()})
for r in tof:
    print(f"{r['d0_lo']:5.0f}-{r['d0_hi']:5.0f} n {r['n_pairs']:6d} pixpix {r['n_pixpix']:5d} | chord med {r['chord']['median_ps']:6.2f} "
          f"p95 {r['chord']['p95_ps']:6.1f} | ip med {r['ip']['median_ps']:6.2f} p95 {r['ip']['p95_ps']:6.1f}"
          + (f" | pfail ip sym {r['ip']['pfail_pixpix_sym'][0]:.4f} asym {r['ip']['pfail_pixpix_asym'][0]:.4f}" if "pfail_pixpix_sym" in r["ip"] else ""))
