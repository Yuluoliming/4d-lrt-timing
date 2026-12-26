"""Phase 1 figures (HSF / mplhep style per .agents/skills/hep-plotting/SKILL.md; Petroff colours, ticks in, vector .pdf +
300 dpi .png; label "ODD ColliderML simulation", never a CMS label).  Input: outputs/phase1/analysis/analysis.json.

  P1-1  layered timing-requirement curve: supported edges relative to prompt S0 (LRT acceptance, full-hit) for the
        inner 4 strip-inclusive edges, the outer long-strip edges and the full detector; 95% bootstrap bands;
        prompt = 1x line; S5 (true along-strip position) as the 1D floor
  P1-2  true H -> ss seed efficiency vs |d0_truth| and r_prod, pi vs p/K, for S0 / S2_50 / S3b / S4 / S5 / S3b sym
  P1-3  S6 robustness: displaced-seed efficiency vs supported edges for the variants of S3b and S5
  P1-4  chord vs IP-referenced time-of-flight residual of true H -> ss daughter hit pairs vs |d0_truth|
Usage: python -I scripts/phase1/p1_figures.py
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

hep.style.use("CMS")   # typography and ticks only; never a CMS label
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 10, "legend.frameon": False})
P6 = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
P10 = ["#3f90da", "#ffa90d", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
FIG = ROOT / "outputs/phase1/figures"
FIG.mkdir(parents=True, exist_ok=True)
A = json.loads((ROOT / "outputs/phase1/analysis/analysis.json").read_text())
NS = A["sample"]["signal_windows"]
RIGHT = rf"$H\to ss$ + $\langle\mu\rangle = 200$ overlay, {NS} windows"
PRE = json.loads((ROOT / "configs/prereg_v3_1.json").read_text())


def header(ax, right=RIGHT, fig=None, y=1.01):
    if fig is None:
        ax.text(0.0, y, r"$\mathbf{ODD}$ $\mathit{ColliderML\ simulation}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=13)
        ax.text(1.0, y, right, transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5)
    else:
        fig.text(0.07, y, r"$\mathbf{ODD}$ $\mathit{ColliderML\ simulation}$", ha="left", va="bottom", fontsize=13)
        fig.text(0.985, y, right, ha="right", va="bottom", fontsize=10.5)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", "and .png")


def yerr(v, lo, hi):
    return [np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)]


def get(d):
    v = d["value"]; lo, hi = d["ci95"]
    nan = float("nan")
    return (nan if v is None else v), (nan if lo is None else lo), (nan if hi is None else hi)


# ======================================================================== P1-1
LADDER = ["S0", "S2_50", "S3b", "S3a", "S4", "S5_center", "S5"]
XLAB = ["S0\nno timing", "S2\npixel 50 ps", "S3b\npix 50 ps\nstrips 1 ns", "S3a\npix 50 ps\nshort 0.5 ns",
        "S4\n100 ps\nall", "S5 centre\n30 ps all\nstrip centre", "S5\n30 ps all\ntrue along"]
SER = [("sup_inner4", r"inner 4 edges P4$\to$S1 ... S3$\to$S4 (STOP #3)", P6[2], "o"),
       ("sup_outer_long", r"outer long-strip edges S4$\to$L1, L1$\to$L2", P6[1], "s"),
       ("sup_total", "full detector (barrel + endcaps + transitions)", P6[0], "D")]
fig, ax = plt.subplots(figsize=(10.5, 6.4))
x = np.arange(len(LADDER))
E = A["edges_signal"]
for cat, lab, col, mk in SER:
    vals = np.array([get(E[f"{n}|full|LRT"]["ratio_to_prompt_S0"][cat]) for n in LADDER])
    ax.fill_between(x, vals[:, 1], vals[:, 2], color=col, alpha=0.22, lw=0)
    ax.plot(x, vals[:, 0], color=col, marker=mk, ms=6.5, lw=1.8, label=lab)
    ax.axhline(vals[-1, 0], xmin=0.03, xmax=0.97, color=col, ls=":", lw=1.2)
ax.axhline(1.0, color="black", ls="--", lw=1.2)
ax.text(len(LADDER) - 1.05, 1.06, "prompt S0 = 1$\\times$", ha="right", va="bottom", fontsize=10)
ax.text(0.985, 0.76, "dotted: S5 (true along-strip position) = 1D floor of each series\nLRT acceptance "
        r"($|d_0| \leq 300$, $|z_0| \leq 500$ mm), full-hit pipeline" "\nbands: 95% event-level bootstrap", transform=ax.transAxes,
        fontsize=9.5, va="top", ha="right")
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels(XLAB, fontsize=9.5)
ax.minorticks_off(); ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs="auto"))
ax.tick_params(axis="x", which="both", top=False)
ax.set_ylabel("Triplet-supported edges / prompt S0", loc="top")
ax.set_xlabel("Timing scenario", loc="right")
ax.legend(loc="upper right", fontsize=9.5)
lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ * 1.8)
header(ax)
save(fig, "fig_p1_1_timing_ladder")

# ======================================================================== P1-2
CURVES = [("S0", "S0 (no timing)", "black", "o", "-"), ("S2_50", "S2 pixel 50 ps", P6[0], "s", "-"),
          ("S3b", "S3b (STOP #3)", P6[2], "D", "-"), ("S4", "S4 100 ps", P6[1], "^", "-"),
          ("S5", "S5 30 ps true along", P6[3], "v", "-"), ("S6_S3b_sym", r"S3b sym ($\beta = 1$)", P6[2], "D", "--")]
D0B = np.array(PRE["binning"]["abs_d0_truth_mm"], float); RPB = np.array(PRE["binning"]["r_prod_mm"], float)
fig, axs = plt.subplots(2, 2, figsize=(13.0, 9.0), gridspec_kw={"hspace": 0.28, "wspace": 0.2})
EF = A["efficiency"]
ylow = []
for r, (grp, glab) in enumerate((("pi", r"$\pi^\pm$"), ("pK", r"$K^\pm$ and $p/\bar{p}$"))):
    for c, (var, edges, xl) in enumerate((("d0", D0B, r"$|d_0^\mathrm{truth}|$ [mm]"), ("rprod", RPB, r"$r_\mathrm{prod}$ [mm]"))):
        ax = axs[r, c]
        disp_edges = edges.copy()
        if var == "d0":
            disp_edges[0] = 0.3
        ctr = np.sqrt(disp_edges[:-1] * disp_edges[1:]) if var == "d0" else 0.5 * (edges[:-1] + edges[1:])
        n_tot = []
        for j, (sc, lab, col, mk, ls) in enumerate(CURVES):
            vals = []
            for i in range(len(edges) - 1):
                key = f"{grp}_{var}_{edges[i]:g}_{edges[i + 1]:g}"
                vals.append(get(EF[key]["by"][f"{sc}|full"]) if key in EF else (np.nan,) * 3)
                if j == 0:
                    n_tot.append(EF[key]["n_seeds"] if key in EF else 0)
            vals = np.array(vals)
            off = (j - 2.5) * (0.035 if var == "d0" else 0.012)
            xx = ctr * 10 ** off if var == "d0" else ctr + off * (edges[-1] - edges[0])
            ylow.extend(vals[np.isfinite(vals[:, 1]), 1])
            ax.errorbar(xx, vals[:, 0], yerr=yerr(vals[:, 0], vals[:, 1], vals[:, 2]), color=col, marker=mk,
                        ms=5, lw=1.4, ls=ls, capsize=0, label=lab, mfc="white" if ls == "--" else col)
        if var == "d0":
            ax.set_xscale("log")
            ax.set_xlim(0.25, 400)
        else:
            ax.set_xlim(edges[0], edges[-1])
        xa = ((np.log10(ctr) - np.log10(0.25)) / (np.log10(400) - np.log10(0.25)) if var == "d0"
              else (ctr - edges[0]) / (edges[-1] - edges[0]))
        raised = False
        for i, nn in enumerate(n_tot):                      # raise a label that would touch its left neighbour
            raised = (i > 0 and xa[i] - xa[i - 1] < 0.09 and not raised)
            edge = xa[i] < 0.04                             # bin centre at the left spine: start the label just inside
            ax.text(0.028 if edge else ctr[i], 0.135 if raised else 0.075, f"{nn}", ha="left" if edge else "center",
                    va="bottom", fontsize=8, color="0.35", transform=ax.transAxes if edge else ax.get_xaxis_transform())
        ax.set_xlabel(xl, loc="right")
        ax.set_ylabel("Seed efficiency (LRT, full-hit)", loc="top")
        ax.text(0.04, 0.93, glab, transform=ax.transAxes, fontsize=12, va="top")
        ax.text(0.96, 0.93, "LRT acceptance, full-hit", transform=ax.transAxes, fontsize=9, va="top", ha="right", color="0.3")
y0 = min(0.8, np.floor((min(ylow) - 0.06) / 0.05) * 0.05)    # one zoomed range for all four panels
for ax in axs.flat:
    ax.set_ylim(y0, 1.06)
fig.subplots_adjust(left=0.07, right=0.985)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, fontsize=9.5, bbox_to_anchor=(0.5, 0.935))
fig.text(0.07, 0.035, r"grey numbers: true seeds per bin ($p_T > 1$ GeV, LRT acceptance); first $|d_0|$ bin [0, 3] mm drawn from 0.3 mm; "
         "error bars: 95% event-level bootstrap", fontsize=9, color="0.35", va="top")
header(None, fig=fig, y=0.945)
save(fig, "fig_p1_2_seed_efficiency")

# ======================================================================== P1-3
STY = {"tail200": ("5% tail 200 ps", "^", P10[0]), "tail500": ("5% tail 500 ps", "^", P10[2]),
       "jit20": ("module jitter 20 ps", "s", P10[1]), "jit50": ("module jitter 50 ps", "s", P10[6]),
       "dead1": ("1% dead modules", "X", P10[4]), "dead5": ("5% dead modules", "X", P10[5]),
       "win1": ("window [-1, +1] ns", "D", P10[3]), "win2": ("window [-1, +2] ns", "D", P10[8]),
       "win5": ("window [-1, +5] ns", "D", P10[9]), "sym": (r"symmetric $\beta = 1$", "o", P10[7])}
fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.6), gridspec_kw={"wspace": 0.22, "top": 0.84, "left": 0.07, "right": 0.975})
handles = {}
for ax, base in zip(axs, ("S3b", "S5")):
    for r_ in A["s6"][base]:
        xv = get(r_["sup_total_rel_promptS0"]); yv = get(r_["eff_displaced"])
        if r_["scenario"] == base:
            lab, mk, col, ms = "base scenario", "*", "black", 15
        else:
            lab, mk, col = STY[r_["scenario"].split("_")[-1]]; ms = 8
        hd = ax.errorbar([xv[0]], [yv[0]], xerr=yerr(np.array([xv[0]]), xv[1], xv[2]), yerr=yerr(np.array([yv[0]]), yv[1], yv[2]),
                         color=col, marker=mk, ms=ms, lw=1.2, capsize=0, ls="none", mfc="white" if mk == "o" else col,
                         zorder=4 if mk == "*" else 3)
        handles.setdefault(lab, hd)
    ax.set_xlabel("Supported edges / prompt S0 (full detector, LRT)", loc="right")
    ax.set_ylabel(r"Displaced seed efficiency ($30 \leq |d_0| \leq 300$ mm)", loc="top", fontsize=12)
    ax.text(0.05, 0.05, f"S6 variants of {base}", transform=ax.transAxes, fontsize=12)
order = ["base scenario"] + [v[0] for v in STY.values()]
fig.legend([handles[k] for k in order if k in handles], [k for k in order if k in handles], loc="upper center", ncol=6,
           fontsize=9, bbox_to_anchor=(0.5, 0.965))
header(None, fig=fig, y=0.97)
save(fig, "fig_p1_3_s6_robustness")

# ======================================================================== P1-4
T = A["tof"]["bins_fine"]
fig, (ax, rax) = plt.subplots(2, 1, figsize=(8.6, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.07})
lo_e = np.array([r["d0_lo"] for r in T]); hi_e = np.array([r["d0_hi"] for r in T]); lo_e[0] = 0.3
ctr = np.sqrt(lo_e * hi_e)
for key, lab, col, mk, off in (("chord_true", "chord distance (pointing-free)", P6[0], "o", 0.97),
                               ("ip_true", "IP-referenced TOF", P6[2], "s", 1.03)):
    ok = [key in r for r in T]
    m = np.array([r[key]["median_ps"] if key in r else np.nan for r in T])
    p16 = np.array([r[key]["p16_ps"] if key in r else np.nan for r in T]); p84 = np.array([r[key]["p84_ps"] if key in r else np.nan for r in T])
    ci = np.array([r[key]["median_ci95"] if key in r else [np.nan, np.nan] for r in T])
    ax.fill_between(ctr * off, p16, p84, color=col, alpha=0.15, lw=0, step=None)
    ax.errorbar(ctr * off, m, yerr=yerr(m, ci[:, 0], ci[:, 1]), color=col, marker=mk, ms=6, lw=1.6, capsize=0, label=f"{lab}: median")
    pf = np.array([get(r[f"pfail_pixpix_{key.split('_')[0]}"]) if f"pfail_pixpix_{key.split('_')[0]}" in r else (np.nan,) * 3 for r in T])
    rax.errorbar(ctr * off, pf[:, 0], yerr=yerr(pf[:, 0], pf[:, 1], pf[:, 2]), color=col, marker=mk, ms=5, lw=1.4, capsize=0)
ax.axhline(0, color="0.4", lw=0.8)
THR = 3 * np.sqrt(2) * 50
ax.axhline(THR, color="0.4", ls="--", lw=1.0)
ax.text(330, THR * 0.97, r"pair cut $3\sqrt{2}\,\sigma$ ($\sigma = 50$ ps)", fontsize=9, color="0.3", va="top", ha="right")
ax.set_xscale("log"); ax.set_xlim(0.25, 400)
ax.set_ylim(min(-15, ax.get_ylim()[0]), max(THR * 1.25, ax.get_ylim()[1]))
ax.set_ylabel(r"$\Delta t - \Delta_\mathrm{dist}/c$ (true times) [ps]", loc="top")
ax.legend(loc="upper left", fontsize=9.5, bbox_to_anchor=(0.0, 0.74))
ax.text(0.03, 0.57, "true hit times and positions of consecutive\nfirst-hit pairs, $H\\to ss$ daughters, $p_T > 1$ GeV\nbands: 16-84%; error bars: 95% CI of the median",
        transform=ax.transAxes, fontsize=9, va="top")
rax.set_xlabel(r"$|d_0^\mathrm{truth}|$ [mm]", loc="right")
rax.set_ylabel("rejected, pix-pix", fontsize=11)
rax.text(0.03, 0.9, r"two-sided $|r + \mathcal{N}(0, \sqrt{2}\,\sigma)| > 3\sqrt{2}\,\sigma$, $\sigma = 50$ ps", transform=rax.transAxes,
         fontsize=9, va="top")
rax.set_ylim(-0.02, max(0.1, rax.get_ylim()[1]))
header(ax)
save(fig, "fig_p1_4_tof_bias")
