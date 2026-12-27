"""Phase 1 addendum (round-4 audit, list A): every number recomputed from the stored production windows
(data/phase1/events, 500 signal + 100 ttbar) and, for the control scenarios, from data/phase1/controls (every 5th
signal window, scripts/phase1/p1_controls.py).  Nothing of Phase 1 is rerun or changed.

Writes outputs/phase1/addendum/addendum_numbers.json and prints a log.
Bootstrap: the Phase 1 event-level bootstrap (scripts/phase1/p1_analysis.py, Boot: 1000 resamples, generator
[20261218, 0xB007]), so a quantity that Phase 1 also reported gets the identical interval.
Usage: python -I scripts/phase1/p1_addendum.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.constants import LONG_STRIP  # noqa: E402
from offset4d.controls import LAYOUT_CA, LAYOUT_CB  # noqa: E402
from offset4d.layers import INNER4_PAIRS, LAYER_DET, LAYER_NAMES  # noqa: E402
from offset4d.p1event import LAYOUT_A, LAYOUT_B, MapCal  # noqa: E402
from offset4d.scenarios_p1 import GROUP_A, GROUP_B, unpack  # noqa: E402
from offset4d.stop3 import BOOT_SEED, N_BOOT, THRESHOLD  # noqa: E402

EV = ROOT / "data/phase1/events"
CT = ROOT / "data/phase1/controls"
OUT = ROOT / "outputs/phase1/addendum"
OUT.mkdir(parents=True, exist_ok=True)
mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
P = len(mc.pairs)
PN = [f"{LAYER_NAMES[b]}->{LAYER_NAMES[c]}" for b, c in mc.pairs]
I4 = [mc.pairs.index(p) for p in INNER4_PAIRS]
SS3 = I4[1:]
IS_ECL = np.array([LAYER_NAMES[b][:2] in ("LN", "LP") or LAYER_NAMES[c][:2] in ("LN", "LP") for b, c in mc.pairs])
LONG_LAYER = np.isin(LAYER_DET, LONG_STRIP)
CORE = ["S0", "S2_30", "S2_50", "S3a", "S3b", "S3a_p30", "S3b_p30", "S4", "S5_center", "S5"]
KS = [(3.0, "S3b")] + [(k, f"S3b_k{k:.1f}") for k in (3.5, 4.0, 4.5, 5.0, 5.5, 6.0)]
R = {}


def log(*a):
    print(*a, flush=True)


class Boot:   # = scripts/phase1/p1_analysis.py
    def __init__(self, n):
        rng = np.random.default_rng([BOOT_SEED, 0xB007])
        self.C = np.stack([np.bincount(r, minlength=n) for r in rng.integers(0, n, size=(N_BOOT, n))]).astype(np.float64)

    def ratio(self, num, den):
        num = np.asarray(num, np.float64); den = np.asarray(den, np.float64)
        v = num.sum() / den.sum()
        b = (self.C @ num) / (self.C @ den)
        return float(v), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def rv(t, nd=4):
    return {"value": round(t[0], nd), "ci95": [round(t[1], nd), round(t[2], nd)]}


def verdict(lo, hi):
    return "SHORT_NOTE" if hi < THRESHOLD else ("PROCEED" if lo >= THRESHOLD else "SCALE_TO_1000")


# ------------------------------------------------------------------------------------------------ production windows
def load(files, with_seeds):
    CA, CB, seeds = [], [], []
    for e, f in enumerate(files):
        z = np.load(f)
        CA.append(z["countsA"]); CB.append(z["countsB"])
        if with_seeds:
            pr = z["seed_prow"]
            seeds.append({"k": z["seed_triple"], "prow": pr, "bA": unpack(z["seed_maskA"], 2 * LAYOUT_A.NSP) if len(pr) else np.zeros((0, 2 * LAYOUT_A.NSP), bool),
                          "bB": unpack(z["seed_maskB"], 2 * LAYOUT_B.NSP) if len(pr) else np.zeros((0, 2 * LAYOUT_B.NSP), bool),
                          "d": {k[2:]: z[k] for k in z.files if k.startswith("d_")}})
    return np.stack(CA), np.stack(CB), seeds


sig_files = sorted(EV.glob("sig_[0-9][0-9][0-9].npz")); tt_files = sorted(EV.glob("tt_[0-9][0-9][0-9].npz"))
assert len(sig_files) == 500 and len(tt_files) == 100
SA, SB, SEEDS = load(sig_files, True)
TA, TB, _ = load(tt_files, False)
bS, bT = Boot(500), Boot(100)
log(f"loaded 500 signal + 100 ttbar windows; pairs {P}, endcap-long-strip pairs {int(IS_ECL.sum())}")


def cnt(A, B, name, q, pipe="full", acc="LRT"):
    """(events, pairs) counts of category q (0 dbl in, 1 dbl out, 2 triplets, 3 sup any A, 4 sup primary A)."""
    if name in GROUP_A:
        return A[:, :, q, LAYOUT_A.bit(name, pipe, acc)].astype(np.float64)
    return B[:, :, q, LAYOUT_B.bit(name, pipe, acc)].astype(np.float64)


def sc(name, q, pipe="full", acc="LRT"):
    return cnt(SA, SB, name, q, pipe, acc)


# ============================================================ A1: STOP #3 readings x k, per-edge decomposition
readings = {"inner4_primary": (I4, 4), "inner4_anyA": (I4, 3), "stripstrip3_primary": (SS3, 4),
            "P4S1_primary": (I4[:1], 4), "all_edges_anyA": (list(range(P)), 3), "all_triplets": (list(range(P)), 2)}
ktab = []
for k, nm in KS:
    row = {"k": k, "scenario": nm}
    for lab, (sel, q) in readings.items():
        t = bS.ratio(sc("S0", q)[:, sel].sum(1), sc(nm, q)[:, sel].sum(1))
        row[lab] = rv(t) | {"verdict_if_operating_point": verdict(t[1], t[2])}
    ktab.append(row)
log("\n=== A1 STOP #3 readings: S0/S3b(k), 500 signal windows, LRT, full-hit")
log("  k   | inner4 primary (frozen) | inner4 any A        | 3 strip-strip prim  | P4->S1 prim | all edges | all triplets")
for r in ktab:
    log(f"  {r['k']:.1f} | " + " | ".join(f"{r[l]['value']:.3f} [{r[l]['ci95'][0]:.3f},{r[l]['ci95'][1]:.3f}] {r[l]['verdict_if_operating_point'][:2]}"
                                       for l in ("inner4_primary", "inner4_anyA", "stripstrip3_primary")) +
        f" | {r['P4S1_primary']['value']:.2f} | {r['all_edges_anyA']['value']:.3f} | {r['all_triplets']['value']:.3f}")
dec = {}
S0_i4 = sc("S0", 4)[:, I4].sum()
for lab, sel in (("inner4", I4), ("P4->S1", I4[:1]), ("S1->S2", I4[1:2]), ("S2->S3", I4[2:3]), ("S3->S4", I4[3:4]), ("3 strip-strip", SS3)):
    s0 = sc("S0", 4)[:, sel].sum(1); s2 = sc("S2_50", 4)[:, sel].sum(1); s3 = sc("S3b", 4)[:, sel].sum(1)
    dec[lab] = {"S0_over_S2_50": rv(bS.ratio(s0, s2), 3), "S2_50_over_S3b": rv(bS.ratio(s2, s3), 3),
                "S0_over_S3b": rv(bS.ratio(s0, s3), 3), "share_of_S0_inner4": round(float(s0.sum() / S0_i4), 4)}
log("\n=== A1 per-edge decomposition at k = 3.0 (primary inner layer)")
for lab, d in dec.items():
    log(f"  {lab:14s} S0/S2_50 {d['S0_over_S2_50']['value']:.3f}  S2_50/S3b {d['S2_50_over_S3b']['value']:.3f}  "
        f"S0/S3b {d['S0_over_S3b']['value']:.3f}  share {d['share_of_S0_inner4']:.3f}")
g127 = np.arange(500) != 127
t_wo = (sc("S0", 4)[g127][:, I4].sum() / sc("S3b", 4)[g127][:, I4].sum())
R["A1_stop3_readings"] = {"k_table": ktab, "decomposition_k3": dec,
                          "acts_default_note": "ACTS main: doublet time cut 5 sigma (default off); k = 5.0 gives the inner4 primary value of the k = 5.0 row",
                          "threshold_note": "3.0 is the project's go/no-go line (prereg stop3), not a physical threshold",
                          "without_g127": {"inner4_primary": round(float(t_wo), 5), "with_g127": round(ktab[0]["inner4_primary"]["value"], 5)}}
log(f"  without window g=127: {t_wo:.5f} (with: {sc('S0', 4)[:, I4].sum() / sc('S3b', 4)[:, I4].sum():.5f})")

# ============================================================ A2: endcap long-strip share, 71-pair numbers
def share(name, q, acc):
    a = sc(name, q, acc=acc)
    return float(a[:, IS_ECL].sum() / a.sum())


part = {}
for lab, sel in (("all_106", np.ones(P, bool)), ("endcap_long_35", IS_ECL), ("other_71", ~IS_ECL)):
    e = sc("S0", 3)[:, sel].sum(1).mean(); t = sc("S0", 2)[:, sel].sum(1).mean()
    pe = sc("S0", 3, acc="prompt")[:, sel].sum(1).mean(); pt_ = sc("S0", 2, acc="prompt")[:, sel].sum(1).mean()
    part[lab] = {"pairs": int(sel.sum()), "S0_LRT_edges_M": round(e / 1e6, 3), "S0_LRT_triplets_M": round(t / 1e6, 2),
                 "triplets_per_edge": round(t / e, 1), "promptS0_edges_M": round(pe / 1e6, 3), "promptS0_triplets_M": round(pt_ / 1e6, 2),
                 "LRT_over_prompt_edges": round(e / pe, 2), "LRT_over_prompt_triplets": round(t / pt_, 2)}
t71 = {}
for nm in CORE:
    t71[nm] = {"edges_over_promptS0": rv(bS.ratio(sc(nm, 3)[:, ~IS_ECL].sum(1), sc("S0", 3, acc="prompt")[:, ~IS_ECL].sum(1)), 3),
               "edges_over_promptS0_all106": rv(bS.ratio(sc(nm, 3).sum(1), sc("S0", 3, acc="prompt").sum(1)), 3),
               "triplets_over_promptS0": rv(bS.ratio(sc(nm, 2)[:, ~IS_ECL].sum(1), sc("S0", 2, acc="prompt")[:, ~IS_ECL].sum(1)), 2),
               "S0_over_X_edges_71": rv(bS.ratio(sc("S0", 3)[:, ~IS_ECL].sum(1), sc(nm, 3)[:, ~IS_ECL].sum(1)), 3)}
R["A2_endcap_long"] = {"pairs_endcap_long": [PN[i] for i in np.where(IS_ECL)[0]], "partition": part,
                       "shares_S0": {"LRT_edges": share("S0", 3, "LRT"), "LRT_triplets": share("S0", 2, "LRT"),
                                     "prompt_edges": share("S0", 3, "prompt"), "prompt_triplets": share("S0", 2, "prompt")},
                       "T1_on_71_pairs": t71}
log("\n=== A2 endcap long-strip region")
for lab, d in part.items():
    log(f"  {lab:15s} {d}")
log(f"  S0 shares of the 35 pairs: {R['A2_endcap_long']['shares_S0']}")
for nm, d in t71.items():
    log(f"  {nm:10s} total edges / prompt S0: 106 pairs {d['edges_over_promptS0_all106']['value']:7.3f}  71 pairs {d['edges_over_promptS0']['value']:7.3f}"
        f"  | triplets/prompt S0 (71) {d['triplets_over_promptS0']['value']:8.2f} | S0/X edges (71) {d['S0_over_X_edges_71']['value']:.3f}")

# ============================================================ A3: T3 denominators
t3 = {}
for nm in CORE:
    i4r = sc(nm, 4, "residual")[:, I4].sum(1); totr = sc(nm, 3, "residual").sum(1)
    t3[nm] = {"inner4_over_residual_promptS0": rv(bS.ratio(i4r, sc("S0", 4, "residual", "prompt")[:, I4].sum(1)), 2),
              "inner4_over_fullhit_promptS0": rv(bS.ratio(i4r, sc("S0", 4, "full", "prompt")[:, I4].sum(1)), 2),
              "total_over_residual_promptS0": rv(bS.ratio(totr, sc("S0", 3, "residual", "prompt").sum(1)), 3),
              "total_over_fullhit_promptS0": rv(bS.ratio(totr, sc("S0", 3, "full", "prompt").sum(1)), 3)}
R["A3_T3_denominators"] = t3
log("\n=== A3 T3 (residual pipeline, LRT): ratio to residual prompt S0 (as in T3) vs to full-hit prompt S0")
for nm, d in t3.items():
    log(f"  {nm:10s} inner4 {d['inner4_over_residual_promptS0']['value']:7.2f} vs {d['inner4_over_fullhit_promptS0']['value']:7.2f}"
        f" | total {d['total_over_residual_promptS0']['value']:6.3f} vs {d['total_over_fullhit_promptS0']['value']:6.3f}")

# ============================================================ A4: S5 split, particle-level efficiency
def bitA(nm, pipe="full", acc="LRT"):
    return LAYOUT_A.bit(nm, pipe, acc)


rows = []
for e, s in enumerate(SEEDS):
    n = len(s["k"])
    if n == 0:
        continue
    d = s["d"]; pr = s["prow"]
    nlong = np.array([LONG_LAYER[list(mc.triples[k])].sum() for k in s["k"]], np.int64)
    rows.append(np.column_stack([np.full(n, e), d["abs_d0"][pr], np.abs(d["z0"][pr]), d["pt"][pr], d["r_prod"][pr],
                                 d["species"][pr], nlong, pr, s["bA"][:, bitA("S0")], s["bA"][:, bitA("S5_center")],
                                 s["bB"][:, LAYOUT_B.bit("S5", "full", "LRT")], s["bA"][:, bitA("S3b")], s["bA"][:, bitA("S4")]]))
S = np.concatenate(rows)
ev, d0, z0, pt, rp, spc, nl, prow = (S[:, i] for i in range(8))
fS0, fS5c, fS5, fS3b, fS4 = (S[:, i].astype(bool) for i in range(8, 13))
disp = (pt > 1) & (d0 >= 30) & (d0 <= 300) & (z0 <= 500)
lrt = (pt > 1) & (d0 <= 300) & (z0 <= 500)


def nsplit(pop):
    out = {}
    for m in (0, 1, 2, 3):
        sel = pop & (nl == m)
        if sel.sum() == 0:
            continue
        out[str(m)] = {"n": int(sel.sum()), "frac": round(float(sel.sum() / pop.sum()), 4),
                       "S0": round(float(fS0[sel].mean()), 4), "S5_center": round(float(fS5c[sel].mean()), 4), "S5": round(float(fS5[sel].mean()), 4)}
    return out


split = nsplit(disp)
extra = disp & fS5 & ~fS0
R["A4_S5_split"] = {"population": "displaced seeds, LRT acceptance (pT > 1, |d0| 30-300, |z0| <= 500)", "n": int(disp.sum()),
                    "by_n_long_strips": split,
                    "LRT_population": {"n": int(lrt.sum()), "by_n_long_strips": nsplit(lrt),
                                       "eff": {"S0": float(fS0[lrt].mean()), "S5_center": float(fS5c[lrt].mean()), "S5": float(fS5[lrt].mean())},
                                       "S5_not_S0": int((lrt & fS5 & ~fS0).sum()), "S5_not_S0_with_long": int((lrt & fS5 & ~fS0 & (nl > 0)).sum())},
                    "eff": {"S0": float(fS0[disp].mean()), "S5_center": float(fS5c[disp].mean()), "S5": float(fS5[disp].mean())},
                    "timing_30ps_pp": round(100 * float(fS5c[disp].mean() - fS0[disp].mean()), 3),
                    "true_along_pp": round(100 * float(fS5[disp].mean() - fS5c[disp].mean()), 3),
                    "S5_not_S0": int(extra.sum()), "S5_not_S0_with_long": int((extra & (nl > 0)).sum()),
                    "S5c_not_S0": int((disp & fS5c & ~fS0).sum())}
log("\n=== A4 S5 split by long strips in the seed (displaced seeds, LRT)")
log(f"  {R['A4_S5_split']}")
# particle level
P_ = []
for e, s in enumerate(SEEDS):
    d = s["d"]
    n = len(d["pt"])
    f = np.zeros((n, 5), bool)
    if len(s["k"]):
        for j, (bits, b) in enumerate(((s["bA"], bitA("S0")), (s["bA"], bitA("S3b")), (s["bA"], bitA("S4")),
                                       (s["bA"], bitA("S5_center")), (s["bB"], LAYOUT_B.bit("S5", "full", "LRT")))):
            np.logical_or.at(f[:, j], s["prow"][bits[:, b]], True)
    hs = np.zeros(n, bool)
    if len(s["k"]):
        hs[np.unique(s["prow"])] = True
    P_.append(np.column_stack([np.full(n, e), d["pt"], d["abs_d0"], np.abs(d["z0"]), d["r_prod"], d["nlayers"], d["species"], hs, f]))
PP = np.concatenate(P_)
ppt, pd0, pz0, prp, pnl, psp = PP[:, 1], PP[:, 2], PP[:, 3], PP[:, 4], PP[:, 5], PP[:, 6]
phas = PP[:, 7].astype(bool); pf = PP[:, 8:13].astype(bool)
acc = (ppt > 1) & (pd0 <= 300) & (pz0 <= 500); dsp = acc & (pd0 >= 30)
pre = (pnl >= 5) & (prp <= 260)
dens = {"displaced_all": dsp, "displaced_ge3_layers": dsp & (pnl >= 3), "displaced_prereg": dsp & pre,
        "LRT_all": acc, "LRT_ge3_layers": acc & (pnl >= 3), "LRT_prereg": acc & pre}
part_eff = {}
for lab, m in dens.items():
    n = int(m.sum())
    part_eff[lab] = {"n": n, "has_map_seed": int((m & phas).sum())}
    for j, nm in enumerate(("S0", "S3b", "S4", "S5_center", "S5")):
        part_eff[lab][nm] = {"found": int((m & pf[:, j]).sum()), "eff": round(float((m & pf[:, j]).sum() / n), 4)}
sp_eff = {}
for i, nm in enumerate(("pi", "K", "p", "e_mu")):
    m = dsp & pre & (psp == i)
    sp_eff[nm] = {"n": int(m.sum()), **{s_: round(float((m & pf[:, j]).sum() / max(m.sum(), 1)), 4) for j, s_ in enumerate(("S0", "S3b", "S4", "S5_center", "S5"))}}
R["A4_particle_level"] = {"definition": "a particle is found if at least one of its in-map seeds is found (LRT, full-hit); prereg "
                                        "signal_definition: H -> ss daughters, pT > 1 GeV, >= 5 layers, r_prod <= 260 mm",
                          "denominators": part_eff, "species_displaced_prereg": sp_eff}
log("\n=== A4 particle-level efficiency")
for lab, d in part_eff.items():
    log(f"  {lab:22s} n {d['n']:5d}  has seed {d['has_map_seed']:5d}  " + "  ".join(f"{nm} {d[nm]['found']} ({100 * d[nm]['eff']:.2f}%)" for nm in ("S0", "S3b", "S4", "S5_center", "S5")))
log(f"  species (displaced, prereg): {sp_eff}")

# ============================================================ A6 / A7: ttbar reference (systematic row)
tt = {}
for lab, (sel, q) in (("inner4_primary", (I4, 4)), ("inner4_anyA", (I4, 3)), ("stripstrip3_primary", (SS3, 4))):
    tt[lab] = rv(bT.ratio(cnt(TA, TB, "S0", q)[:, sel].sum(1), cnt(TA, TB, "S3b", q)[:, sel].sum(1)))
sigv = ktab[0]["inner4_primary"]["value"]
R["A7_systematics"] = {"ttbar_pu200_S0_over_S3b": tt, "overlay_minus_ttbar_rel": round((sigv - tt["inner4_primary"]["value"]) / tt["inner4_primary"]["value"], 4)}
log(f"\n=== A7 ttbar_pu200 windows: {tt}; overlay - ttbar = {R['A7_systematics']['overlay_minus_ttbar_rel'] * 100:.2f}%")

# ============================================================ A10: control scenarios (every 5th signal window)
cfiles = sorted(CT.glob("sig_[0-9][0-9][0-9].npz"))
if cfiles:
    gs = [int(f.stem[4:]) for f in cfiles]
    CC = [np.load(f) for f in cfiles]
    chk = np.array([c["check_ok"] for c in CC])
    names_chk = list(CC[0]["check_names"])
    log(f"\n=== A10 controls: {len(cfiles)} windows (g = {gs[0]} ... {gs[-1]}), reference checks all OK: {bool(chk.all())}")
    CCA = np.stack([c["countsCA"] for c in CC]); CCB = np.stack([c["countsCB"] for c in CC])
    sub = np.array(gs)
    bC = Boot(len(cfiles))

    def cc(name, q, pipe="full", acc="LRT"):
        if name in LAYOUT_CA.names:
            return CCA[:, :, q, LAYOUT_CA.bit(name, pipe, acc)].astype(np.float64)
        if name in LAYOUT_CB.names:
            return CCB[:, :, q, LAYOUT_CB.bit(name, pipe, acc)].astype(np.float64)
        return cnt(SA[sub], SB[sub], name, q, pipe, acc)          # a production scenario on the same windows

    ctl = {}
    for nm in LAYOUT_CA.names + LAYOUT_CB.names + ["S6_S3b_dead1", "S6_S3b_dead5", "S6_S5_dead1", "S6_S5_dead5", "S4", "S6_S5_sym",
                                                   "S6_S3b_tail500", "S6_S3b_jit50", "S6_S3b_win2", "S6_S3b_win1"]:
        row = {}
        for lab, (sel, q) in readings.items():
            row[lab] = rv(bC.ratio(cc("S0", q)[:, sel].sum(1), cc(nm, q)[:, sel].sum(1)), 3)
        row["total_edges_over_promptS0"] = rv(bC.ratio(cc(nm, 3).sum(1), cc("S0", 3, acc="prompt").sum(1)), 3)
        row["inner4_over_promptS0"] = rv(bC.ratio(cc(nm, 4)[:, I4].sum(1), cc("S0", 4, acc="prompt")[:, I4].sum(1)), 2)
        ctl[nm] = row
    # seed efficiencies on the control windows
    seff = {}
    srow = []
    for c, g in zip(CC, gs):
        s = SEEDS[g]
        if len(c["seed_triple"]) == 0:
            continue
        uA = unpack(c["seed_maskCA"], 2 * LAYOUT_CA.NSP); uB = unpack(c["seed_maskCB"], 2 * LAYOUT_CB.NSP)
        d = s["d"]; pr = s["prow"]
        dsel = (d["pt"][pr] > 1) & (d["abs_d0"][pr] >= 30) & (d["abs_d0"][pr] <= 300) & (np.abs(d["z0"][pr]) <= 500)
        cols = {nm: uA[:, LAYOUT_CA.bit(nm, "full", "LRT")] for nm in LAYOUT_CA.names}
        cols.update({nm: uB[:, LAYOUT_CB.bit(nm, "full", "LRT")] for nm in LAYOUT_CB.names})
        for nm in ("S6_S3b_dead1", "S6_S3b_dead5", "S6_S3b_tail500", "S6_S3b_jit50", "S6_S3b_win2", "S6_S3b_win1", "S4"):
            cols[nm] = s["bA"][:, LAYOUT_A.bit(nm, "full", "LRT")]
        for nm in ("S6_S5_dead1", "S6_S5_dead5", "S6_S5_sym"):
            cols[nm] = s["bB"][:, LAYOUT_B.bit(nm, "full", "LRT")]
        cols["_ev"] = np.full(len(pr), g); cols["_disp"] = dsel; cols["_sp"] = d["species"][pr]
        srow.append(cols)
    keys = [k for k in srow[0] if not k.startswith("_")]
    M = {k: np.concatenate([r[k] for r in srow]) for k in keys + ["_ev", "_disp", "_sp"]}
    disp_c = M["_disp"].astype(bool); s0f = M["S0"].astype(bool)
    evs = M["_ev"]; uev = {g: i for i, g in enumerate(gs)}
    evi = np.array([uev[g] for g in evs])

    def seff_boot(found, den):
        num = np.bincount(evi[den], weights=found[den].astype(float), minlength=len(gs))
        dd = np.bincount(evi[den], minlength=len(gs)).astype(float)
        return rv(bC.ratio(num, dd), 4)

    for k in keys:
        f = M[k].astype(bool)
        seff[k] = {"displaced_eff": seff_boot(f, disp_c), "retention_of_S0_found": seff_boot(f, disp_c & s0f),
                   "proton_displaced_eff": seff_boot(f, disp_c & (M["_sp"] == 2))}
    R["A10_controls"] = {"windows": gs, "reference_checks": dict(zip(names_chk, [bool(v) for v in chk.all(0)])),
                         "edges": ctl, "seeds": seff, "n_displaced_seeds": int(disp_c.sum())}
    log("  scenario          inner4prim S0/X  ss3 S0/X  P4S1 S0/X  alledges S0/X | disp eff   retention  | p disp eff")
    for k in keys:
        e = ctl.get(k)
        es = f"{e['inner4_primary']['value']:7.3f} [{e['inner4_primary']['ci95'][0]:.2f},{e['inner4_primary']['ci95'][1]:.2f}] {e['stripstrip3_primary']['value']:7.3f} {e['P4S1_primary']['value']:7.3f} {e['all_edges_anyA']['value']:7.3f}" if e else " " * 50
        log(f"  {k:17s} {es} | {100 * seff[k]['displaced_eff']['value']:6.2f}%  {100 * seff[k]['retention_of_S0_found']['value']:6.2f}%"
            f" | {100 * seff[k]['proton_displaced_eff']['value']:6.2f}%")
else:
    log("\n=== A10 controls: no control windows yet")

# hit retention of every control (5 control windows, rebuilt; no kernel)
sys.path.insert(0, str(ROOT / "scripts/phase1"))
from offset4d.controls import CONTROLS_A, measure  # noqa: E402
from offset4d.timing import crn_draws  # noqa: E402
from offset4d.window import Store, overlay_window  # noqa: E402
import p1_controls as PC  # noqa: E402
sig = PC.Signal()
pu = {s_: Store(ROOT / f"data/phase1/pileup_only/compact/shard_{s_:02d}", salt=s_) for s_ in range(11)}
man = dict(np.load(ROOT / "data/phase1/overlay_manifest.npz"))
kept = {c.name: [] for c in CONTROLS_A}
for g in (0, 100, 200, 300, 400):
    w = overlay_window(g, sig, pu, man, 500)
    x, y, z = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    dr = crn_draws(len(x), g)
    for c in CONTROLS_A:
        kept[c.name].append(measure(c, w["t_window"], w["det"].astype(np.int64), w["mod"], x, y, z, dr)[2].mean())
R["A10_hit_retention_5windows"] = {k: round(float(np.mean(v)), 4) for k, v in kept.items()}
log(f"\n=== hit retention (5 windows): {R['A10_hit_retention_5windows']}")

(OUT / "addendum_numbers.json").write_text(json.dumps(R, indent=1))
log(f"\nwrote {OUT / 'addendum_numbers.json'}")
