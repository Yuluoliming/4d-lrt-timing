"""Reworked Phase 1 figures (round-4 audit, P1-1 ... P1-4) -> outputs/phase1/figures/v2/.
The Phase 1 originals in outputs/phase1/figures/ are hashed in the frozen phase1_metrics.json and are left untouched.
Inputs: outputs/phase1/analysis/analysis.json (Phase 1), outputs/phase1/addendum/figures_v2_data.json
(scripts/phase1/p1_figures_v2_data.py).  Style: .agents/skills/hep-plotting/SKILL.md (Petroff colours, ticks in, vector
.pdf + 300 dpi .png, "ODD ColliderML simulation", never a CMS label).
Usage: python -I scripts/phase1/p1_figures_v2.py
"""
import hashlib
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
import matplotlib.ticker  # noqa: E402
import mplhep as hep  # noqa: E402

hep.style.use("CMS")   # typography and ticks only; never a CMS label
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 10, "legend.frameon": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
                     "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3})
P6 = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
P10 = ["#3f90da", "#ffa90d", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
FIG = ROOT / "outputs/phase1/figures/v2"
FIG.mkdir(parents=True, exist_ok=True)
A = json.loads((ROOT / "outputs/phase1/analysis/analysis.json").read_text())
D = json.loads((ROOT / "outputs/phase1/addendum/figures_v2_data.json").read_text())
NS = A["sample"]["signal_windows"]
NC = len(D["controls_windows"])
RIGHT = r"$\sqrt{s}$ = 14 TeV, $B$ = 3 T"
SAMPLE = rf"$H\to ss$ + $\langle\mu\rangle = 200$ overlay, {NS} windows"
WRITTEN = []


def header(ax=None, fig=None, y=1.01, x0=0.07, x1=0.985):
    if fig is None:
        ax.text(0.0, y, r"$\mathbf{ODD}$ $\mathit{ColliderML\ simulation}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=13)
        ax.text(1.0, y, RIGHT, transform=ax.transAxes, ha="right", va="bottom", fontsize=11)
    else:
        fig.text(x0, y, r"$\mathbf{ODD}$ $\mathit{ColliderML\ simulation}$", ha="left", va="bottom", fontsize=13)
        fig.text(x1, y, RIGHT, ha="right", va="bottom", fontsize=11)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.06, **kw)
        WRITTEN.append(p)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", "and .png")


def yerr(v, lo, hi):
    v, lo, hi = (np.asarray(a, float) for a in (v, lo, hi))
    return [np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)]


def trip(x):
    return (np.nan, np.nan, np.nan) if x is None else tuple(np.nan if v is None else v for v in x)


# ======================================================================== P1-1
LADDER = ["S0", "S2_50", "S3b", "S3a", "S4", "S5_center", "S5"]
XLAB = ["S0\nno timing", "S2\npixel 50 ps", "S3b\npix 50 ps\nstrips 1 ns", "S3a\npix 50 ps\nshort 0.5 ns",
        "S4\n100 ps\nall", "S5 centre\n30 ps all\nstrip centre", "S5\n30 ps all\ntrue along"]
GATES = [("S0_gate", "gate only\nat S3b\n(no pairs)"), ("P50_gate", "pixel 50 ps\npairs\n+ gate"),
         ("S3b_gate", "S3b pairs\n+ gate"), ("S0_hw2", "ideal\nwindow\n[-1, +2] ns")]
SER = [("sup_inner4", r"inner 4 edges P4$\to$S1, S1$\to$S2, S2$\to$S3, S3$\to$S4 (primary inner layer)", P6[2], "o"),
       ("sup_outer_long", r"outer long-strip edges S4$\to$L1, L1$\to$L2", P6[1], "s"),
       ("sup_total", "full detector (barrel + endcaps + transitions)", P6[0], "D")]
have_gates = "P1_1_gates" in D and NC > 0
xg = np.arange(len(LADDER) + 1, len(LADDER) + 1 + len(GATES)) if have_gates else np.array([])
fig, ax = plt.subplots(figsize=(12.0 if have_gates else 10.5, 6.6))
x = np.arange(len(LADDER))
E = A["edges_signal"]
for cat, lab, col, mk in SER:
    vals = np.array([trip((lambda d: (d["value"], *d["ci95"]))(E[f"{n}|full|LRT"]["ratio_to_prompt_S0"][cat])) for n in LADDER])
    ax.errorbar(x, vals[:, 0], yerr=yerr(vals[:, 0], vals[:, 1], vals[:, 2]), color=col, marker=mk, ms=7, ls="none",
                capsize=0, lw=1.2, label=lab, zorder=3)
    ax.hlines(vals[-1, 0], -0.45, len(LADDER) - 0.55, color=col, ls="--", lw=0.9, zorder=1)
    if have_gates:
        gv = np.array([trip(D["P1_1_gates"][g][cat]) for g, _ in GATES])
        ax.errorbar(xg, gv[:, 0], yerr=yerr(gv[:, 0], gv[:, 1], gv[:, 2]), color=col, marker=mk, ms=7, ls="none", capsize=0,
                    lw=1.2, mfc="white", mew=1.4, zorder=3)
    if cat == "sup_inner4":
        for n, dy in (("S0", 1.18), ("S3b", 1.18)):
            v = vals[LADDER.index(n), 0]
            ax.text(LADDER.index(n) + 0.12, v * dy, f"{v:.1f}" + r"$\times$", color=col, fontsize=10.5, va="bottom", ha="left")
ax.axhline(1.0, color="black", ls=":", lw=1.0)
ax.text(-0.35, 1.05, r"prompt S0 = 1$\times$", ha="left", va="bottom", fontsize=10)
ax.plot([], [], color="0.35", ls="--", lw=0.9, label="S5 (30 ps, true along-strip position), per series")
if have_gates:
    ax.axvline(len(LADDER), ymax=0.76, color="0.6", ls="-", lw=0.6)
    ax.text(np.mean(xg), 0.04, f"time-gate controls (open markers, {NC} window{'s' if NC != 1 else ''})", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=9.5, color="0.3")
ax.set_yscale("log")
ticks = list(x) + list(xg)
ax.set_xticks(ticks); ax.set_xticklabels(XLAB + ([g[1] for g in GATES] if have_gates else []), fontsize=9.5)
ax.set_xlim(-0.6, (xg[-1] if have_gates else x[-1]) + 0.6)
ax.minorticks_off(); ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs="auto"))
ax.tick_params(axis="x", which="both", top=False, bottom=False)
ax.set_ylabel("Triplet-supported edges / prompt S0", loc="top")
ax.set_xlabel("Timing scenario", loc="right")
lo_, hi_ = ax.get_ylim(); ax.set_ylim(0.15, hi_ * 6)
ax.legend(loc="upper right", fontsize=9.5, ncol=1)
fig.text(0.125, -0.005, SAMPLE + "; LRT acceptance ($|d_0| \\leq 300$, $|z_0| \\leq 500$ mm), full-hit pipeline.\n"
         "Each series is divided by its own prompt-S0 count (same edges, same category). "
         "95% event-level bootstrap intervals are smaller than the markers.", fontsize=9.5, va="top", color="0.25")
header(ax)
save(fig, "fig_p1_1_timing_ladder_v2")

# ======================================================================== P1-2
CURVES = [("S0", "S0 (no timing)", "black", "o", True), ("S2_50", "S2 pixel 50 ps", P6[0], "s", True),
          ("S3b", "S3b pix 50 ps, strips 1 ns", P6[2], "D", True), ("S4", "S4 100 ps", P6[1], "^", True),
          ("S5_center", "S5 strip centre", P6[3], "v", False), ("S5", "S5 30 ps, true along-strip", P6[3], "v", True),
          ("S6_S5_sym", r"S5 symmetric window ($\beta = 1$)", P6[5], "P", True)]
PRE = json.loads((ROOT / "configs/prereg_v3_1.json").read_text())
EF = D["P1_2_eff_species"]
SPN = [("pi", r"$\pi^\pm$"), ("K", r"$K^\pm$"), ("p", r"$p/\bar{p}$")]
VAR = [("d0", r"$|d_0^\mathrm{truth}|$ [mm]"), ("rprod", r"$r_\mathrm{prod}$ [mm]")]
fig = plt.figure(figsize=(13.0, 13.2))
gs = fig.add_gridspec(6, 2, height_ratios=[1, 0.11] * 3, hspace=0.0, wspace=0.2, left=0.075, right=0.985, top=0.9, bottom=0.085)
for r, (spn, slab) in enumerate(SPN):
    ylo = []
    axes_row = []
    for c, (var, xl) in enumerate(VAR):
        ax = fig.add_subplot(gs[2 * r, c]); nax = fig.add_subplot(gs[2 * r + 1, c], sharex=ax)
        rows = EF[f"{spn}_{var}"]
        lo_e = np.array([b["lo"] for b in rows]); hi_e = np.array([b["hi"] for b in rows])
        edges_lab = np.r_[lo_e, hi_e[-1]]
        if var == "d0":
            lo_e[0] = 0.3
            ctr = np.sqrt(lo_e * hi_e); width = np.log10(hi_e / lo_e)
        else:   # r_prod bins drawn with equal width, ticks at the bin edges
            lo_e = np.arange(len(rows), dtype=float); hi_e = lo_e + 1.0
            ctr = lo_e + 0.5; width = hi_e - lo_e
        for j, (sc, lab, col, mk, filled) in enumerate(CURVES):
            vals = np.array([trip(b[sc]) for b in rows])
            off = (j - (len(CURVES) - 1) / 2) / len(CURVES) * 0.7
            xx = ctr * 10 ** (off * width) if var == "d0" else ctr + off * width
            ok = np.isfinite(vals[:, 0])
            ax.errorbar(xx[ok], vals[ok, 0], yerr=yerr(vals[ok, 0], vals[ok, 1], vals[ok, 2]), color=col, marker=mk, ms=5.5,
                        lw=1.1, ls="none", capsize=0, mfc=col if filled else "white", mew=1.2, label=lab)
            ylo.extend(vals[ok, 1])
        for e_ in np.r_[lo_e, hi_e[-1]]:
            ax.axvline(e_, color="0.82", lw=0.7, zorder=0)
            nax.axvline(e_, color="0.82", lw=0.7, zorder=0)
        if var == "d0":
            ax.set_xscale("log"); ax.set_xlim(0.3, 300)
        else:
            ax.set_xlim(lo_e[0], hi_e[-1])
            nax.set_xticks(np.arange(len(rows) + 1)); nax.set_xticklabels([f"{v:g}" for v in edges_lab])
            nax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for i, b in enumerate(rows):
            nax.text(ctr[i], 0.5, f"{b['n_seeds']}", ha="center", va="center", fontsize=9, color="0.3")
        nax.set_yticks([]); nax.tick_params(axis="x", which="both", top=False)
        nax.text(-0.01, 0.5, "seeds", transform=nax.transAxes, ha="right", va="center", fontsize=9, color="0.3")
        ax.tick_params(axis="x", which="both", labelbottom=False)
        if r == len(SPN) - 1:
            nax.set_xlabel(xl, loc="right")
        else:
            nax.tick_params(axis="x", which="both", labelbottom=False)
        ax.set_ylabel("Seed-level efficiency", loc="top", fontsize=12)
        ax.text(0.03, 0.08, slab, transform=ax.transAxes, fontsize=13, va="bottom")
        axes_row.append(ax)
    y0 = np.floor((np.nanmin(ylo) - 0.01) / 0.02) * 0.02
    for ax in axes_row:
        ax.set_ylim(max(0.0, y0), 1.012)
h, l = fig.axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.53, 0.955))
fig.text(0.075, 0.03, "Seed level: true $H\\to ss$ seeds (consecutive first-hit layer triples in the map), $p_T > 1$ GeV, LRT acceptance, "
         "full-hit pipeline.\nVertical lines: bin edges (first $|d_0|$ bin [0, 3] mm drawn from 0.3 mm; $r_\\mathrm{prod}$ bins drawn with equal width); "
         "points spread within the bin. "
         "Error bars: 95% event-level bootstrap.", fontsize=9, color="0.3", va="top")
header(fig=fig, y=0.962, x0=0.075)
save(fig, "fig_p1_2_seed_efficiency_v2")

# ======================================================================== P1-3
STY = {"tail200": ("5% tail 200 ps", "^", P10[0]), "tail500": ("5% tail 500 ps", "^", P10[2]),
       "jit20": ("module offsets 20 ps", "s", P10[1]), "jit50": ("module offsets 50 ps", "s", P10[6]),
       "dead1": ("1% dead modules", "X", P10[4]), "dead5": ("5% dead modules", "X", P10[5]),
       "win1": ("window [-1, +1] ns", "D", P10[3]), "win2": ("window [-1, +2] ns", "D", P10[8]),
       "win5": ("window [-1, +5] ns", "D", P10[9]), "sym": (r"symmetric $\beta = 1$", "o", P10[7])}
CSTY = {"S5_jit50_recal": ("50 ps offsets, test $\\sigma$ = 58.3 ps (recal.)", "s", P10[6]),
        "S5_tail500_flag": ("5% tail 500 ps, flagged", "^", P10[2]),
        "S3b_t5x": ("5% tail at 5$\\times$ core", "v", P6[5]), "S3b_t5x_flag": ("5% tail at 5$\\times$ core, flagged", "v", P6[5]),
        "S5_t5x": ("5% tail at 5$\\times$ core", "v", P6[5]), "S5_t5x_flag": ("5% tail at 5$\\times$ core, flagged", "v", P6[5])}
OPEN = {"S5_jit50_recal", "S5_tail500_flag", "S3b_t5x_flag", "S5_t5x_flag"}
fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.6), sharex=True, sharey=True,
                        gridspec_kw={"wspace": 0.06, "top": 0.8, "left": 0.07, "right": 0.975})
handles = {}
for ax, base in zip(axs, ("S3b", "S5")):
    ax.axhline(0, color="0.5", lw=0.7); ax.axvline(1, color="0.5", lw=0.7)
    for r_ in D["P1_3_production"][base]:
        xv = trip(r_["edges_rel_base"]); yv = trip(r_["d_eff_pp"])
        if r_["scenario"] == base:
            continue
        lab, mk, col = STY[r_["scenario"].split("_")[-1]]
        hd = ax.errorbar([xv[0]], [yv[0]], xerr=yerr([xv[0]], [xv[1]], [xv[2]]), yerr=yerr([yv[0]], [yv[1]], [yv[2]]),
                         color=col, marker=mk, ms=8, lw=1.1, capsize=0, ls="none", zorder=3)
        handles.setdefault(lab, hd)
    for r_ in D.get("P1_3_controls", {}).get(base, []):
        if r_["scenario"] not in CSTY or r_["d_eff_pp"] is None:
            continue
        lab, mk, col = CSTY[r_["scenario"]]
        xv = trip(r_["edges_rel_base"]); yv = trip(r_["d_eff_pp"])
        hd = ax.errorbar([xv[0]], [yv[0]], xerr=yerr([xv[0]], [xv[1]], [xv[2]]), yerr=yerr([yv[0]], [yv[1]], [yv[2]]),
                         color=col, marker=mk, ms=9, lw=1.1, capsize=0, ls="none", mfc="white" if r_["scenario"] in OPEN else col,
                         mew=1.5, zorder=4)
        handles.setdefault(lab, hd)
    ax.set_xscale("log"); ax.set_xlim(0.35, 3.0)
    ax.set_xticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3]); ax.set_xticklabels(["0.4", "0.5", "0.7", "1", "1.5", "2", "3"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(f"Supported edges / {base} (full detector, LRT)", loc="right")
    ax.text(0.04, 0.05, f"variants of {base}", transform=ax.transAxes, fontsize=12)
axs[0].set_ylabel(r"$\Delta$ displaced seed efficiency vs base [pp]", loc="top", fontsize=12)
order = [v[0] for v in STY.values()] + list(dict.fromkeys(v[0] for v in CSTY.values()))
fig.legend([handles[k] for k in order if k in handles], [k for k in order if k in handles], loc="upper center", ncol=4,
           fontsize=9, bbox_to_anchor=(0.52, 0.955))
fig.text(0.07, 0.0, f"Displaced seeds: $30 \\leq |d_0| \\leq 300$ mm, full-hit. S6 production scenarios: {NS} windows. Controls (5$\\times$ core tails, "
         f"recalibrated, flagged): {NC} window{'s' if NC != 1 else ''}, each relative to its base on the same windows; open = flagged or recalibrated.\n"
         "Error bars: 95% event-level bootstrap of the paired difference / ratio. Flagged: tail hits carry their own $\\sigma$.",
         fontsize=9, color="0.3", va="top")
header(fig=fig, y=0.965)
save(fig, "fig_p1_3_s6_robustness_v2")

# ======================================================================== P1-4
T = D["P1_4_tof"]["bins"]
fig, (ax, tax, rax) = plt.subplots(3, 1, figsize=(8.8, 10.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.2], "hspace": 0.06})
lo_e = np.array([r["d0_lo"] for r in T]); hi_e = np.array([r["d0_hi"] for r in T]); lo_e[0] = 0.3
ctr = np.sqrt(lo_e * hi_e)
CONV = (("chord", "chord distance $|x_j - x_i|/c$ (Phase 1 pair test)", P6[0], "o", 0.96),
        ("ip", "IP-referenced $(|x_j| - |x_i|)/c$", P6[2], "s", 1.04))
for key, lab, col, mk, off in CONV:
    m = np.array([r[key]["median_ps"] for r in T]); ci = np.array([r[key]["median_ci95"] for r in T])
    p16 = np.array([r[key]["p16_ps"] for r in T]); p84 = np.array([r[key]["p84_ps"] for r in T])
    ax.fill_between(np.r_[lo_e, hi_e[-1]], np.r_[p16, p16[-1]], np.r_[p84, p84[-1]], step="post", color=col, alpha=0.15, lw=0)
    ax.errorbar(ctr * off, m, yerr=yerr(m, ci[:, 0], ci[:, 1]), color=col, marker=mk, ms=6, lw=1.3,
                capsize=0, ls="none", label=f"{lab}: median, 16-84% band")
    p95 = np.array([r[key]["p95_ps"] for r in T]); p99 = np.array([r[key]["p99_ps"] for r in T])
    tax.stairs(p95, np.r_[lo_e, hi_e[-1]], color=col, lw=1.6, label=f"{key}: 95th percentile")
    tax.stairs(p99, np.r_[lo_e, hi_e[-1]], color=col, lw=1.2, ls="--", label=f"{key}: 99th percentile")
    for wn, filled in (("asym", True), ("sym", False)):
        pf = np.array([trip(r[key].get(f"pfail_pixpix_{wn}")) for r in T])
        rax.errorbar(ctr * off * (1.0 if filled else 1.02), pf[:, 0], yerr=yerr(pf[:, 0], pf[:, 1], pf[:, 2]), color=col, marker=mk,
                     ms=5.5, lw=1.1, capsize=0, ls="none", mfc=col if filled else "white", mew=1.2,
                     label=f"{key}, {'asymmetric (default)' if filled else 'symmetric'}")
ax.axhline(0, color="0.4", lw=0.7)
THR = 3 * np.sqrt(2) * 50
tax.axhline(THR, color="0.4", ls=":", lw=1.0)
tax.text(0.33, THR * 1.08, r"pair cut $3\sqrt{2}\,\sigma$ ($\sigma = 50$ ps)", fontsize=9, color="0.3", va="bottom")
ax.set_xscale("log"); ax.set_xlim(0.3, 300)
ax.set_ylim(-15, 100)
ax.set_ylabel(r"$\Delta t - \Delta_\mathrm{dist}/c$ (true) [ps]", loc="top")
ax.legend(loc="upper left", fontsize=9.5)
ax.text(0.03, 0.68, "true hit times and positions of consecutive first-hit pairs,\n$H\\to ss$ daughters, $p_T > 1$ GeV; "
        "error bars: 95% CI of the median\nIP-referenced: convention of the closed, unmerged\nacts-project/acts#5610",
        transform=ax.transAxes, fontsize=9, va="top")
tax.set_yscale("log"); tax.set_ylim(5, 4000)
tax.set_ylabel("tail [ps]", fontsize=12)
tax.legend(loc="upper left", fontsize=8.5, ncol=2)
rax.set_xlabel(r"$|d_0^\mathrm{truth}|$ [mm]", loc="right")
rax.set_ylabel("rejected, pix-pix", fontsize=12)
rax.set_ylim(-0.005, max(0.1, np.nanmax([trip(r["ip"].get("pfail_pixpix_sym"))[2] for r in T]) * 1.6))
rax.legend(loc="upper left", fontsize=8.5, ncol=2, bbox_to_anchor=(0.0, 0.9))
for i, r in enumerate(T):
    rax.text(ctr[i], 0.97, f"{r['n_pixpix']}", transform=rax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color="0.35")
rax.text(0.02, 0.5, "top row: pixel-pixel pairs per bin; $\\sigma = 50$ ps, $k = 3$\nasymmetric: upper edge $+\\,0.25\\,d/c$ "
         r"($\beta_\mathrm{min} = 0.8$)", transform=rax.transAxes, ha="left", fontsize=8.5, color="0.3")
for a_ in (ax, tax, rax):
    for e_ in np.r_[lo_e, hi_e[-1]]:
        a_.axvline(e_, color="0.88", lw=0.6, zorder=0)
header(ax)
save(fig, "fig_p1_4_tof_bias_v2")

man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in WRITTEN}
(FIG / "SHA256SUMS.txt").write_text("".join(f"{h}  {n}\n" for n, h in sorted(man.items())))
print("wrote", FIG / "SHA256SUMS.txt")
