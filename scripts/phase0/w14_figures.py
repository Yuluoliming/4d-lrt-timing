"""Phase 0 diagnostic figures (HSF / mplhep style, .agents/skills/hep-plotting/SKILL.md): vector .pdf + 300 dpi .png.

  P0-1  DDG4 primary-vertex fix, before / after: (a) cumulative L_xy of the PDG 36 decay reconstructed from the b-hadron
        production vertices, against the frozen 5,000-event generator reference; (b) first barrel layer hit by
        generator final-state charged particles (pT > 1 GeV, |eta| < 1).
  P0-2  pile-up overlay closure per barrel layer (0.7323 normalisation, without replacement) with the frozen +-2% gate.
Inputs: outputs/phase0/w12/w12_same_event_n10.json, outputs/phase0/w12/genonly_s_decay_n5000_rerun_arrays.npz,
        outputs/phase0/w14/overlay_closure.json.   Output: outputs/phase0/figures/.
Usage: python -I scripts/phase0/w14_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401  (MPLCONFIGDIR on E:)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
from scipy.stats import beta  # noqa: E402

hep.style.use("CMS")   # typography and ticks only; never a CMS label (ODD / ColliderML simulation)
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 10, "legend.frameon": False})
P6 = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
FIG = ROOT / "outputs/phase0/figures"
FIG.mkdir(parents=True, exist_ok=True)


def header(fig_or_ax, right, y=1.01, fig=False):
    kw = dict(transform=(fig_or_ax.transFigure if fig else fig_or_ax.transAxes), va="bottom")
    fig_or_ax.text(0.0 if not fig else 0.06, y, r"$\mathbf{ODD}$ $\mathit{ColliderML\ simulation}$", ha="left", fontsize=13, **kw)
    fig_or_ax.text(1.0 if not fig else 0.985, y, right, ha="right", fontsize=11, **kw)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", "and .png")


def cp(k, n, cl=0.95):
    a = (1 - cl) / 2
    return (0.0 if k == 0 else beta.ppf(a, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - a, k + 1, n - k))


# ======================================================================== P0-1
S = json.loads((ROOT / "outputs/phase0/w12/w12_same_event_n10.json").read_text())
ref = np.load(ROOT / "outputs/phase0/w12/genonly_s_decay_n5000_rerun_arrays.npz")
runs = [("unfixed_n10", "image DDG4, 10 events", P6[4], "-"),
        ("fixed_n10_same_events", "#1717 fix, same 10 events", P6[1], "-"),
        ("fixed_n50", "#1717 fix, 50 events", P6[0], "-")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"wspace": 0.24})
grid = np.logspace(-1, 4, 800)
lab_ref = f"generator only (reference)\n{len(ref['Lxy'])} decays"
a1.step(grid, np.searchsorted(np.sort(ref["Lxy"]), grid, side="right") / len(ref["Lxy"]), where="post",
        color="black", ls="--", lw=1.6, label=lab_ref, zorder=4)
for key, lab, col, ls in runs:
    v = np.sort(np.asarray(S[key]["s_Lxy"]))
    ks = S[key]["gate_ii"]["ks_Lxy"]["p"]
    a1.step(grid, np.searchsorted(v, grid, side="right") / len(v), where="post", color=col, ls=ls, lw=2.0,
            label=f"{lab}\n{len(v)} decays, KS $p$ = {ks:.2g}", zorder=3)
a1.set_xscale("log")
a1.set_xlim(0.1, 1e4)
a1.set_ylim(0, 1.05)
a1.set_xlabel(r"$s$ decay $L_{xy}$ from $b$-hadron vertices [mm]", loc="right")
a1.set_ylabel(r"Fraction of decays with $L_{xy} \leq x$", loc="top")
a1.text(0.13, 0.55, "collapsed onto the\nprimary vertex", color=P6[4], fontsize=10, ha="left", va="center")
a1.legend(loc="lower right", fontsize=9.5, bbox_to_anchor=(0.99, 0.02), labelspacing=0.7)
a1.text(0.03, 0.95, "(a)", transform=a1.transAxes, ha="left", va="top", fontsize=12)

cats = ["P1", "P2", "P3", "P4", "SS1", "other"]
x = np.arange(len(cats))
w = 0.26
for i, (key, lab, col, _) in enumerate(runs):
    g = S[key]["gate_iii"]
    n = g["n"]
    k = np.array([g["first_hit_counts"][c] for c in cats])
    f = k / n
    lo_hi = np.array([cp(int(kk), n) for kk in k])
    yerr = np.vstack([f - lo_hi[:, 0], lo_hi[:, 1] - f])
    a2.bar(x + (i - 1) * w, f, width=w, color=col, alpha=0.85, label=f"{lab}, $N$ = {n}", zorder=2)
    a2.errorbar(x + (i - 1) * w, f, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.0, capsize=2.0, zorder=3)
a2.axhline(0.93, color=P6[2], ls="--", lw=1.1, zorder=1)
a2.text(5.45, 0.93 * 1.12, "STOP #2 (iii): 95% upper bound on P1 must be below 0.93", color=P6[2], fontsize=9.5, ha="right", va="bottom")
a2.set_yscale("log")
a2.set_ylim(2e-3, 3.0)
a2.set_xticks(x)
a2.set_xticklabels(["Pixel\nL1", "Pixel\nL2", "Pixel\nL3", "Pixel\nL4", "Short\nstrip L1", "other"], rotation=0, fontsize=10)
a2.tick_params(axis="x", which="minor", bottom=False, top=False)
a2.set_xlabel("First barrel layer with a SimHit", loc="right")
a2.set_ylabel("Fraction of charged particles", loc="top")
leg = a2.legend(loc="upper right", fontsize=9.5, bbox_to_anchor=(1.0, 0.86), title_fontsize=9,
                title="generator final state, $|q|>0$, $p_T>1$ GeV, $|\\eta|<1$\nerror bars: 95% Clopper-Pearson")
leg._legend_box.align = "left"
a2.text(0.03, 0.95, "(b)", transform=a2.transAxes, ha="left", va="top", fontsize=12)
a1.text(0.0, 1.01, r"$\mathbf{ODD}$ $\mathit{ColliderML\ simulation}$", transform=a1.transAxes, ha="left", va="bottom", fontsize=13)
a2.text(1.0, 1.01, r"higgs_portal $H\to ss\to b\bar{b}b\bar{b}$, $m_s$ = 55 GeV, $c\tau$ = 100 mm, $\langle\mu\rangle$ = 0",
        transform=a2.transAxes, ha="right", va="bottom", fontsize=11)
save(fig, "fig_p0_1_ddg4_fix_before_after")

# ======================================================================== P0-2
C = json.loads((ROOT / "outputs/phase0/w14/overlay_closure.json").read_text())
lay = ["P1", "P2", "P3", "P4", "S1", "S2", "S3", "S4", "L1", "L2"]
idx = [C["categories"].index(f"{l} all") for l in lay]
v = 100 * np.array(C["closure_analytic"])[idx]
c68 = 100 * np.array(C["ci68"])[:, idx]
c95 = 100 * np.array(C["ci95"])[:, idx]
rl = 100 * np.array(C["closure_realised"])[idx]
x = np.arange(len(lay))
fig, ax = plt.subplots(figsize=(8.6, 5.2))
ax.axhspan(-2, 2, color="0.93", zorder=0)
ax.axhline(0, color="0.35", lw=0.9, zorder=1)
for s in (-2, 2):
    ax.axhline(s, color=P6[2], ls="--", lw=1.1, zorder=1)
ax.errorbar(x - 0.12, v, yerr=[v - c95[0], c95[1] - v], fmt="none", ecolor=P6[0], elinewidth=1.0, capsize=3, zorder=2)
ax.errorbar(x - 0.12, v, yerr=[v - c68[0], c68[1] - v], fmt="o", color=P6[0], ms=6.5, elinewidth=3.2, capsize=0, zorder=3,
            label=r"$0.7323 \times$ mean per stored row (inner bar: bootstrap 68%, outer: 95%)")
ax.plot(x + 0.12, rl, "s", mfc="white", mec=P6[1], mew=1.8, ms=6.5, zorder=3,
        label=f"realised overlay, {C['realised_rows_used']} rows drawn without replacement")
ax.set_xticks(x)
ax.set_xticklabels(["Pixel L1", "L2", "L3", "L4", "Short strip L1", "L2", "L3", "L4", "Long strip L1", "L2"], rotation=30, ha="right", fontsize=10)
ax.tick_params(axis="x", which="minor", bottom=False, top=False)
ax.set_xlim(-0.6, 9.6)
ax.set_ylim(-8.0, 10.5)
ax.set_xlabel("Barrel layer", loc="right")
ax.set_ylabel(r"Closure: $N^{\rm pu200}_{\rm hits} / N^{\rm overlay}_{\rm hits} - 1$ [%]", loc="top")
from matplotlib.lines import Line2D  # noqa: E402
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], color=P6[2], ls="--", lw=1.1)); l.append(r"frozen closure gate: $|$analytic$|$ $\leq$ 2% per barrel layer")
ax.legend(h, l, loc="upper left", fontsize=9.5, bbox_to_anchor=(0.0, 0.97))
ax.text(0.985, 0.075, f"{C['ttbar_events']} ttbar_pu200 events ({C['pu_vertices_per_event']:.0f} pile-up vertices / event) vs "
        f"pileup_only_pu0 ({C['pileup_rows']} rows)", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
header(ax, r"$\langle\mu\rangle$ = 200, all hits incl. out-of-time")
save(fig, "fig_p0_2_overlay_closure")
