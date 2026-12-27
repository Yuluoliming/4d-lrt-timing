"""The nine figures of the paper at print size -> paper/figures/*.pdf (included 1:1 by LaTeX, no scaling).

Canvas: 6.1 in (15.5 cm) wide for upright figures, 9.0 in (23 cm) for the sideways one.  Text is at least 7.5 pt (sub- and
superscripts are smaller, as in any formula).  Inputs are the files read by the archived scripts r5_figures_p1.py and
r5_figures.py in scripts/phase2_exploratory/; nothing outside paper/figures/ is written.  Every figure is checked before it is
saved: font sizes, text outside the canvas, text on text, text or legend on data.
  python -I scripts/phase3/paper_figures.py [NAME ...]      draw
  python -I scripts/phase3/paper_figures.py --verify        draw in memory; compare every plotted number with the archived code,
                                                            repeat the layout checks, and compare the result with the files on disk
"""
import contextlib
import io
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/phase3"), str(ROOT / "scripts/phase2_exploratory")]
import r5_figures as Q  # noqa: E402   data access and helpers only
import ttf_fonts  # noqa: E402
from table_rows import LAB as NAMES  # noqa: E402

F, np, plt, mpl, num, Line2D = Q.F, Q.np, Q.plt, Q.mpl, Q.num, Q.Line2D
P10, STY, trip, yerr, HEAD, RIGHT = F.P10, F.STY, F.trip, F.yerr, Q.HEAD, F.RIGHT
P6 = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
OUT = ROOT / "paper/figures"
W, WL = 6.1, 9.0
T0, T1, T2 = 7.5, 8.0, 9.0        # annotations and legends / tick labels / axis labels
LAB = {k: v.replace("$", "") for k, v in NAMES.items()}
LAB.update({"S0_true_along": "no timing, truth ref.", "S5": "30 ps, truth ref."})
ttf_fonts.use_truetype()                          # TrueType (Type 42) instead of Type 3 fonts
plt.rcParams.update({"font.size": T1, "axes.labelsize": T2, "xtick.labelsize": T1, "ytick.labelsize": T1, "legend.fontsize": T0,
                     "axes.titlesize": T1, "figure.titlesize": T2, "legend.title_fontsize": T1, "legend.frameon": False, "axes.linewidth": 0.8, "lines.markeredgewidth": 0.7,
                     "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
                     "xtick.major.pad": 3, "ytick.major.pad": 3, "axes.labelpad": 2.5,
                     "legend.handletextpad": 0.4, "legend.columnspacing": 1.2, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.4})
NOX = mpl.ticker.NullLocator
FIGS = {}


def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); fig.data_axis = {}
    return fig


def rect(fig, l, b, w, h):
    """Axes from inches."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([l / fw, b / fh, w / fw, h / fh])


def header(fig, ax_left, ax_right, dy=3.0):
    """Experiment line above the axes (or at a height in inches from the top)."""
    a, b = ax_left.get_position(), ax_right.get_position(); fh = fig.get_size_inches()[1]
    y = a.y1 + dy / 72 / fh if dy < 20 else 1 - 13.5 / 72 / fh
    fig.text(a.x0, y, HEAD, ha="left", va="bottom", fontsize=8.5); fig.text(b.x1, y, RIGHT, ha="right", va="bottom", fontsize=8.5)


def points(ax, x, v, col, mk, **k):
    """Markers with 95% intervals; v has the columns value, low, high."""
    o = {"ms": 3.6, "lw": 0.8, "ls": "none", "capsize": 0, **k}
    return ax.errorbar(x, v[:, 0], yerr=yerr(*v.T), color=col, marker=mk, **o)


def figure(name):
    def wrap(f):
        FIGS[name] = f
        return f
    return wrap


# ------------------------------------------------------------------------------------------------ seed level
A = json.loads((ROOT / "outputs/phase1/analysis/analysis.json").read_text())
D = json.loads((ROOT / "outputs/phase1/addendum/figures_v2_data.json").read_text())
STACK = {"S0": "no\ntiming", "S0_true_along": "no\ntiming,\ntruth\nref.", "S2_50": "pixels\n50 ps", "S3b": "50 ps\n+ 1 ns", "S3a": "50 ps\n+ 0.5 ns", "S4": "100 ps\nevery-\nwhere",
         "S5_center": "30 ps,\n1D\nstrips", "S5": "30 ps,\ntruth\nref.", "S0_gate": "time\ngate", "P50_gate": "50 ps\npairs\n+ gate", "S3b_gate": "50 ps\n+ 1 ns\n+ gate",
         "G100_gate": "100 ps\ngate", "S0_hw2": "ideal\nwindow"}


@figure("P1_1_timing_ladder")
def ladder():
    lad = ["S0", "S2_50", "S3b", "S3a", "S4", "S5_center", "S5"]; gates = ["S0_gate", "P50_gate", "S3b_gate", "S0_hw2"]
    ser = [("sup_inner4", r"four inner edges P4$\to$S1, S1$\to$S2, S2$\to$S3, S3$\to$S4 (primary)", P6[2], "o"),
           ("sup_outer_long", r"outer long-strip edges S4$\to$L1, L1$\to$L2", P6[1], "s"), ("sup_total", "full detector (1D strip-centre geometry)", P6[0], "D")]
    fig = canvas(W, 3.9); ax = rect(fig, 0.55, 0.62, 5.5, 3.05); x = np.arange(7); xg = np.arange(4) + 7.4; E = A["edges_signal"]
    for cat, lab, col, mk in ser:
        v = np.array([trip((lambda d: (d["value"], *d["ci95"]))(E[f"{n}|full|LRT"]["ratio_to_prompt_S0"][cat])) for n in lad])
        points(ax, x, v, col, mk, ms=5, label=lab, zorder=3)
        ax.hlines(v[-1, 0], -0.45, 6.45, color=col, ls="--", lw=0.8, zorder=1)
        points(ax, xg, np.array([trip(D["P1_1_gates"][g][cat]) for g in gates]), col, mk, ms=5, mfc="white", mew=1.1, zorder=3)
        if cat == "sup_inner4":
            for i in (0, 2):
                ax.text(i + 0.16, v[i, 0] * 1.05, f"{v[i, 0]:.1f}" + r"$\times$", color=col, fontsize=T1, va="bottom", ha="left")
    ax.axhline(1.0, color="black", ls=":", lw=0.8); ax.text(-0.4, 1.05, r"prompt, no timing = 1$\times$", ha="left", va="bottom", fontsize=T0)
    ax.plot([], [], color="0.35", ls="--", lw=0.8, label="30 ps, truth ref., for each series")
    ax.axvline(6.7, ymax=0.73, color="0.6", lw=0.6)
    ax.text(xg.mean(), 0.03, f"time-gate controls\n(open markers, {len(D['controls_windows'])} windows)", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=T0, color="0.3")
    ax.set_yscale("log"); ax.set_ylim(0.15, ax.get_ylim()[1] * 7); ax.yaxis.set_minor_locator(mpl.ticker.LogLocator(subs="auto"))
    ax.set_xticks([*x, *xg], [STACK[c] for c in lad + gates], fontsize=T0); ax.set_xlim(-0.55, xg[-1] + 0.55); ax.xaxis.set_minor_locator(NOX())
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_ylabel("supported edges / prompt, no timing", loc="top"); ax.set_xlabel("timing scenario", loc="right"); ax.legend(loc="upper right")
    header(fig, ax, ax)
    return fig


@figure("P1_2_seed_efficiency")
def seed_efficiency():
    cur = [("S0", "black", "o", 1), ("S2_50", P6[0], "s", 1), ("S3b", P6[2], "D", 1), ("S4", P6[1], "^", 1), ("S5_center", P6[3], "v", 0), ("S5", P6[3], "v", 1), ("S6_S5_sym", P6[5], "P", 1)]
    lab = {**LAB, "S6_S5_sym": r"30 ps, truth ref., symmetric ($\beta = 1$)"}
    fig = canvas(W, 7.3); EF = D["P1_2_eff_species"]; H, S, w = 1.80, 0.19, 2.38
    for r, (sp, sl) in enumerate((("pi", r"$\pi^\pm$"), ("K", r"$K^\pm$"), ("p", r"$p/\bar{p}$"))):
        row, ylo = [], []
        for c, (var, xl) in enumerate((("d0", r"true $|d_0|$ [mm]"), ("rprod", r"true production radius $r_\mathrm{prod}$ [mm]"))):
            left = 0.55 + c * (w + 0.62); b0 = 0.42 + (2 - r) * (H + S + 0.07)
            ax = rect(fig, left, b0 + S, w, H); nax = rect(fig, left, b0, w, S); nax.sharex(ax)
            rows = EF[f"{sp}_{var}"]; lo = np.array([b["lo"] for b in rows]); hi = np.array([b["hi"] for b in rows]); lab_e = np.r_[lo, hi[-1]]
            if var == "d0":
                lo[0] = 0.3; ctr = np.sqrt(lo * hi); wid = np.log10(hi / lo)
            else:                                        # bins drawn with equal width
                lo = np.arange(len(rows), dtype=float); hi = lo + 1; ctr = lo + 0.5; wid = hi - lo
            for j, (sc, col, mk, fill) in enumerate(cur):
                v = np.array([trip(b[sc]) for b in rows]); off = (j - 3) / 7 * 0.7; xx = ctr * 10 ** (off * wid) if var == "d0" else ctr + off * wid; ok = np.isfinite(v[:, 0])
                points(ax, xx[ok], v[ok], col, mk, ms=3.0, mfc=col if fill else "white", label=lab[sc]); ylo.extend(v[ok, 1])
            for e in np.r_[lo, hi[-1]]:
                ax.axvline(e, color="0.85", lw=0.5, zorder=0); nax.axvline(e, color="0.85", lw=0.5, zorder=0)
            if var == "d0":
                ax.set_xscale("log"); ax.set_xlim(0.3, 300)
            else:
                ax.set_xlim(0, hi[-1]); nax.set_xticks(np.arange(len(rows) + 1), [f"{e:g}" for e in lab_e]); nax.xaxis.set_minor_locator(NOX())
            for i, b in enumerate(rows):
                nax.text(ctr[i], 0.46, f"{b['n_seeds']}", ha="center", va="center", fontsize=T0, color="0.3")
            nax.set_yticks([]); nax.yaxis.set_minor_locator(NOX()); nax.tick_params(axis="x", which="both", top=False, labelbottom=r == 2)
            nax.text(-0.015, 0.46, "seeds", transform=nax.transAxes, ha="right", va="center", fontsize=T0, color="0.3")
            ax.tick_params(axis="x", which="both", labelbottom=False); ax.text(0.03, 0.05, sl, transform=ax.transAxes, fontsize=10, va="bottom")
            if r == 2:
                nax.set_xlabel(xl, loc="right")
            if c == 0:
                ax.set_ylabel("seed-level efficiency", loc="top")
            row.append(ax)
        for ax in row:
            ax.set_ylim(max(0.0, np.floor((np.nanmin(ylo) - 0.01) / 0.02) * 0.02), 1.012)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, prune="lower"))
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1 - 0.19 / 7.3))
    header(fig, fig.axes[0], fig.axes[2], dy=99)
    return fig


@figure("P1_3_robustness")
def robustness():
    sty = {"tail200": ("5% tail of 200 ps", "^", P10[0]), "tail500": ("5% tail of 500 ps", "^", P10[2]), "jit20": ("module offsets 20 ps", "s", P10[1]), "jit50": ("module offsets 50 ps", "s", P10[6]),
           "dead1": ("1% dead modules", "X", P10[4]), "dead5": ("5% dead modules", "X", P10[5]), "win1": ("window [-1, +1] ns", "D", P10[3]), "win2": ("window [-1, +2] ns", "D", P10[8]),
           "win5": ("window [-1, +5] ns", "D", P10[9]), "sym": (r"symmetric window ($\beta = 1$)", "o", P10[7])}
    t5, t5f = (r"5% tail of $5\,\sigma_t$", "v", P6[5]), (r"5% tail of $5\,\sigma_t$, flagged", "v", P6[5])
    cs = {"S5_jit50_recal": ("offsets 50 ps, recalibrated", "s", P10[6]), "S5_tail500_flag": ("5% tail of 500 ps, flagged", "^", P10[2]), "S3b_t5x": t5, "S5_t5x": t5, "S3b_t5x_flag": t5f, "S5_t5x_flag": t5f}
    zx, zy = (0.966, 1.009), (-1.95, 0.35); hand = {}
    fig = canvas(W, 4.35); w = 2.70; first = None
    for c, base in enumerate(("S3b", "S5")):
        ax = rect(fig, 0.50 + c * (w + 0.12), 0.42, w, 2.90); z = ax.inset_axes([0.60, 0.31, 0.37, 0.42])
        for a in (ax, z):
            a.axhline(0, color="0.5", lw=0.6); a.axvline(1, color="0.5", lw=0.6)
        for r in D["P1_3_production"][base]:
            if r["scenario"] == base:
                continue
            x, y = trip(r["edges_rel_base"]), trip(r["d_eff_pp"]); lab, mk, col = sty[r["scenario"].split("_")[-1]]
            hand.setdefault(lab, ax.errorbar([x[0]], [y[0]], xerr=yerr([x[0]], [x[1]], [x[2]]), yerr=yerr([y[0]], [y[1]], [y[2]]), color=col, marker=mk, ms=5, lw=0.9, ls="none", zorder=3))
            if zx[0] < x[0] < zx[1] and zy[0] < y[0] < zy[1]:
                z.errorbar([x[0]], [y[0]], yerr=yerr([y[0]], [y[1]], [y[2]]), color=col, marker=mk, ms=5, lw=0.9, ls="none", zorder=3)
        for r in D["P1_3_controls"][base]:
            if r["scenario"] in cs and r["d_eff_pp"] is not None:
                x, y = trip(r["edges_rel_base"]), trip(r["d_eff_pp"]); lab, mk, col = cs[r["scenario"]]; op = r["scenario"].endswith(("recal", "flag"))
                hand.setdefault(lab, ax.errorbar([x[0]], [y[0]], xerr=yerr([x[0]], [x[1]], [x[2]]), yerr=yerr([y[0]], [y[1]], [y[2]]), color=col, marker=mk, ms=5.5, lw=0.9, ls="none", mfc="white" if op else col, mew=1.1, zorder=4))
        ax.set_xscale("log"); ax.set_xlim(0.35, 3.0); ax.set_xticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3], ["0.4", "0.5", "0.7", "1", "1.5", "2", "3"]); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        z.set_xlim(*zx); z.set_ylim(*zy); z.set_xticks([0.97, 0.99], ["0.97", "0.99"]); z.set_yticks([0, -1]); z.tick_params(which="both", length=2.5, labelsize=T0); z.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.01)); z.yaxis.set_minor_locator(NOX())
        ind = ax.indicate_inset_zoom(z, edgecolor="0.35", lw=0.7)
        for i, k in enumerate(ind.connectors if hasattr(ind, "connectors") else ind[1]):
            k.set_visible(i == 3)
        z.text(0.05, 0.05, "magnified\n(linear)", transform=z.transAxes, fontsize=T0, va="bottom")
        ax.text(0.04, 0.03, f"base: {LAB[base]}", transform=ax.transAxes, fontsize=T1); ax.set_xlabel("supported edges / base scenario", loc="right")
        if c == 0:
            ax.set_ylabel(r"$\Delta$ displaced seed efficiency [pp]", loc="top"); first = ax
        else:
            ax.sharey(first); ax.tick_params(axis="y", labelleft=False)
    lo = min(a.dataLim.y0 for a in (fig.axes[0], fig.axes[1])); first.set_ylim(lo - 1.6, 1.2)
    order = [v[0] for v in sty.values()] + list(dict.fromkeys(v[0] for v in cs.values()))
    fig.legend([hand[k] for k in order], order, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1 - 0.19 / 4.35))
    header(fig, first, fig.axes[1], dy=99)
    return fig


@figure("P1_4_tof_bias")
def tof_bias():
    T = D["P1_4_tof"]["bins"]; fig = canvas(W, 5.9); l, w = 0.55, 5.45
    ax, tax, rax = rect(fig, l, 3.27, w, 2.38), rect(fig, l, 1.87, w, 1.34), rect(fig, l, 0.42, w, 1.39)
    lo = np.array([r["d0_lo"] for r in T]); hi = np.array([r["d0_hi"] for r in T]); lo[0] = 0.3; ctr = np.sqrt(lo * hi); e = np.r_[lo, hi[-1]]
    for key, lab, sh, col, mk, off in (("chord", r"chord $|\mathbf{x}_j - \mathbf{x}_i|/c$ (pair test used here)", "chord", P6[0], "o", 0.96), ("ip", r"distances to the interaction point, $(|\mathbf{x}_j| - |\mathbf{x}_i|)/c$", "interaction point", P6[2], "s", 1.04)):
        g = lambda k: np.array([r[key][k] for r in T]); p16, p84, ci = g("p16_ps"), g("p84_ps"), g("median_ci95")
        ax.fill_between(e, np.r_[p16, p16[-1]], np.r_[p84, p84[-1]], step="post", color=col, alpha=0.15, lw=0)
        points(ax, ctr * off, np.c_[g("median_ps"), ci], col, mk, ms=4.2, label=lab)
        tax.stairs(g("p95_ps"), e, color=col, lw=1.2, label=f"{sh}, 95th percentile"); tax.stairs(g("p99_ps"), e, color=col, lw=1.0, ls="--", label=f"{sh}, 99th percentile")
        for wn, fill in (("asym", 1), ("sym", 0)):
            points(rax, ctr * off * (1.0 if fill else 1.02), np.array([trip(r[key][f"pfail_pixpix_{wn}"]) for r in T]), col, mk, ms=4.2, mfc=col if fill else "white", mew=0.9, label=f"{sh}, {'asymmetric' if fill else 'symmetric'} window")
    thr = 3 * np.sqrt(2) * 50; ax.axhline(0, color="0.4", lw=0.6); tax.axhline(thr, color="0.4", ls=":", lw=0.8)
    tax.text(0.33, thr * 1.1, r"pair cut $3\sqrt{2}\,\sigma$ ($\sigma$ = 50 ps)", fontsize=T0, color="0.3", va="bottom")
    ax.set_ylim(-15, 100); ax.set_ylabel(r"$\Delta t - \Delta_\mathrm{dist}/c$ (true) [ps]", loc="top"); ax.legend(loc="upper left")
    ax.text(0.02, 0.80, "markers: median; bands: 16–84%", transform=ax.transAxes, fontsize=T0, va="top", color="0.3")
    tax.set_yscale("log"); tax.set_ylim(5, 9000); tax.set_ylabel("tail [ps]"); tax.legend(loc="upper left", ncol=2)
    rax.set_xlabel(r"true $|d_0|$ [mm]", loc="right"); rax.set_ylabel("rejected fraction"); rax.set_ylim(-0.005, 0.24)
    rax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 0.88))
    rax.text(0.32, 0.965, "pairs:", transform=rax.get_xaxis_transform(), ha="left", va="top", fontsize=T0, color="0.35")
    for i, r in enumerate(T):
        rax.text(ctr[i] * (1.12 if i == 0 else 1), 0.965, f"{r['n_pixpix']}", transform=rax.get_xaxis_transform(), ha="center", va="top", fontsize=T0, color="0.35")
    for a in (ax, tax, rax):
        a.set_xscale("log"); a.set_xlim(0.3, 300)
        a.tick_params(axis="x", which="both", labelbottom=a is rax)
        for q in e:
            a.axvline(q, color="0.88", lw=0.5, zorder=0)
    header(fig, ax, ax)
    return fig


# ------------------------------------------------------------------------------------------------ track level
SER = ("S0", "S0_true_along", "S0_gate", "S2_50", "S3b", "S4", "S5")


def key(c, **k):
    return Line2D([], [], color=STY[c][0], marker=STY[c][1], ls="none", ms=4.5 if STY[c][1] != "*" else 6, label=LAB[c], **k)


@figure("P2_1_eff_vs_d0_rprod")
def eff_d0_rprod():
    B = F.BODY["test"]["truth_bins"]; fig = canvas(W, 7.2); w, h = 2.62, 1.98
    for i, pt in enumerate(("all", "WP1", "WP2")):
        for j, (var, xl) in enumerate((("abs_d0", r"true $|d_0|$ [mm]"), ("r_prod", r"true production radius $r_\mathrm{prod}$ [mm]"))):
            ax = rect(fig, 0.5 + j * (w + 0.24), 0.42 + (2 - i) * (h + 0.1), w, h)
            for k, c in enumerate(SER):
                rows = B[f"{c}|full-LRT"][pt][var]
                points(ax, np.arange(len(rows)) + (k - 3) * 0.085, np.array([trip(r["eff"]) for r in rows]), *STY[c], ms=3.6 if STY[c][1] != "*" else 5)
            ax.set_xticks(np.arange(len(rows)), F.bin_labels(rows)); ax.set_xlim(-0.55, len(rows) - 0.45); ax.xaxis.set_minor_locator(NOX()); ax.set_ylim(0, 1.15)
            ax.text(0.97, 0.965, F.PT_NAME[pt], transform=ax.transAxes, ha="right", va="top", fontsize=T1)
            ax.tick_params(labelbottom=i == 2, labelleft=j == 0)
            if i == 2:
                ax.set_xlabel(xl, loc="right")
            if j == 0:
                ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    fig.legend(handles=[key(c) for c in SER], loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1 - 0.19 / 7.2)); header(fig, fig.axes[0], fig.axes[1], dy=99)
    return fig


@figure("P2_1_eff_by_species")
def eff_species():
    B = F.BODY["test"]["truth_bins"]; fig = canvas(W, 2.95); w = 1.78
    for j, pt in enumerate(("all", "WP1", "WP2")):
        ax = rect(fig, 0.5 + j * (w + 0.09), 0.42, w, 1.95)
        for k, c in enumerate(SER):
            sp = B[f"{c}|full-LRT"][pt]["species"][:3]
            points(ax, np.arange(3) + (k - 3) * 0.1, np.array([trip(r["eff"]) for r in sp]), *STY[c], ms=3.6 if STY[c][1] != "*" else 5)
        n = [r["n"] for r in sp]; ax.set_xticks(range(3), [rf"$\pi^\pm$ ({n[0]})", rf"$K^\pm$ ({n[1]})", rf"$p, \bar p$ ({n[2]})"]); ax.xaxis.set_minor_locator(NOX())
        ax.set_xlim(-0.55, 2.55); ax.set_ylim(0, 1.15); ax.text(0.04, 0.965, F.PT_NAME[pt], transform=ax.transAxes, ha="left", va="top", fontsize=T0); ax.tick_params(labelleft=j == 0)
        if j == 0:
            ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    ax.set_xlabel("true species (particles)", loc="right")
    fig.legend(handles=[key(c) for c in SER], loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1 - 0.19 / 2.95)); header(fig, fig.axes[0], ax, dy=99)
    return fig


def frontier(ax, o, xk, c, ls="-", pur="pur50", wps=True, floor=None):
    fx = lambda x: np.where(np.asarray(x, float) <= 0, floor, x) if floor is not None else np.asarray(x, float)
    pts, par = F.frontier_xy(o, xk, pur); col, mk = STY[c]
    if wps:
        ax.plot(fx(pts[:, 0].astype(float)), pts[:, 1].astype(float), ls="none", marker=mk, ms=2.2, mew=0.3, color=col, alpha=0.28)
    p = np.array([q[:2] for q in par], float); ax.plot(fx(p[:, 0]), p[:, 1], ls=ls, color=col, lw=1.1, drawstyle="steps-post")
    for wp, m in (("WP1", "s"), ("WP2", "D")) if wps else ():
        d = o["points"][wp][pur]["full"]; ax.plot(fx(trip(d[xk])[0]), trip(d["eff"])[0], marker=m, ms=4.6, mfc="white", mec=col, mew=1.1, ls="none")


def floor_line(ax, fl):
    if fl is not None:
        ax.axvline(fl, color="0.55", ls="--", lw=0.7, zorder=0); ax.set_xlim(left=fl / 10 ** 0.42)
        ax.text(fl / 1.12, 0.05, "rate = 0", rotation=90, color="0.4", fontsize=T0, ha="right", va="bottom", transform=ax.get_xaxis_transform())


@figure("P2_2_frontiers")
def frontiers():
    S = "test"; LS = {"S0_true_along": (0, (4, 1.5))}; fig = canvas(WL, 5.2); w, h = 2.51, 1.84
    axs = [[rect(fig, 0.5 + j * (w + 0.46), 0.42 + (1 - i) * (h + 0.42), w, h) for j in range(3)] for i in range(2)]
    for ax, xk, pur, xl in ((axs[0][0], "displaced_fake", "pur50", r"displaced fake rate ($|d_0|$ > 3 mm)"), (axs[0][1], "fake", "pur50", "total fake rate"),
                            (axs[0][2], "dup", "pur50", "duplicate rate"), (axs[1][0], "displaced_fake", "pur75", r"displaced fake rate, purity $\geq$ 0.75")):
        ax.set_xscale("log"); fl = F.zero_floor([x for c in SER for x in F.panel_xs(F.ctl(S, c), xk, pur)])
        for c in SER:
            frontier(ax, F.ctl(S, c), xk, c, LS.get(c, "-"), pur, floor=fl)
        floor_line(ax, fl); ax.set_xlabel(xl, loc="right"); ax.set_ylabel(rf"efficiency (purity $\geq$ {0.5 if pur == 'pur50' else 0.75:g})", loc="top")
    axs[0][0].axvline(0.05, color="0.4", ls=":", lw=0.8); axs[0][0].text(0.058, 0.05, "5%", color="0.3", fontsize=T0, transform=axs[0][0].get_xaxis_transform())
    ax = axs[1][1]; ax.set_xscale("log"); ks = ((3, None, "-"), (4, "4.0", "--"), (5, "5.0", ":"))
    kc = [(b, ls, b if k is None else f"{b}_k{k}") for b in ("S3b", "S4", "S5") for _, k, ls in ks]
    fl = F.zero_floor([x for _, _, c in kc for x in F.panel_xs(F.ctl(S, c), "displaced_fake", wps=False)])
    for b, ls, c in kc:
        frontier(ax, F.ctl(S, c), "displaced_fake", b, ls, wps=False, floor=fl)
    floor_line(ax, fl); ax.set_xlabel(r"displaced fake rate ($|d_0|$ > 3 mm)", loc="right"); ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    ax.legend(handles=[Line2D([], [], color="k", ls=ls, lw=1.1, label=rf"pair window {k}$\sigma$") for k, _, ls in ks], loc="lower right")
    ax = axs[1][2]; T = F.BODY["ttbar"]; ax.set_xscale("log")
    for c, o in T["controls"].items():
        col, mk = STY[c]
        for pt, mfc, fs in (("all", "none", "full"), ("WP1", col, "full"), ("WP1_pt_d0", col, "left")):
            f, e = trip(o[pt]["pur50"]["fake"]), trip(o[pt]["pur50"]["eff"])
            ax.errorbar(f[0], e[0], xerr=[[f[0] - f[1]], [f[2] - f[0]]], yerr=[[e[0] - e[1]], [e[2] - e[0]]], marker=mk, ms=4.6, mfc=mfc, mec=col, color=col, ls="none", lw=0.7, fillstyle=fs)
    a = T["acts_ckf"]["pt_gt1_absd0_lt3"]["pur50"]; ax.plot(trip(a["fake"])[0], trip(a["eff"])[0], marker="*", ms=9, color="k", ls="none")
    dot = dict(marker="o", ls="none", ms=4.5)
    ax.legend(handles=[key(c) for c in T["controls"]] + [Line2D([], [], mfc="none", mec="k", label="all candidates", **dot), Line2D([], [], color="k", label="WP1", **dot),
              Line2D([], [], color="k", fillstyle="left", label="WP1, cuts", **dot), Line2D([], [], marker="*", color="k", ms=8, ls="none", label="ACTS CKF, cuts")], loc="lower left", ncol=2)
    ax.text(0.03, 0.655, rf"$t\bar t$, {T['n_events']} events, $\geq$ 5 layers", transform=ax.transAxes, ha="left", va="top", fontsize=T0)
    ax.set_xlabel("total fake rate", loc="right"); ax.set_ylabel(r"prompt efficiency (purity $\geq$ 0.5)", loc="top")
    for a in fig.axes:
        a.set_ylim(0, 1.05)
    hs = [Line2D([], [], color=STY[c][0], ls=LS.get(c, "-"), lw=1.3, label=LAB[c]) for c in SER] + [Line2D([], [], marker=m, mfc="white", mec="k", ls="none", ms=4.6, label=F.PT_NAME[p]) for m, p in (("s", "WP1"), ("D", "WP2"))]
    hs += [Line2D([], [], marker="o", color="k", alpha=0.35, ls="none", ms=2.6, label="24 grid points")]
    fig.legend(handles=hs, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1 - 0.19 / 5.2), handlelength=2.0); header(fig, axs[0][0], axs[0][2], dy=99)
    return fig


@figure("P2_3_slow_llp")
def slow_llp():
    N, T, B = num("slow"), num("test"), F.BODY["slow"]["truth_bins"]; ser = ["S0", "S0_gate", "G100_gate", "G100_gate_up3ns", "G100_gate_up5ns", "S3b", "S4", "S5"]
    sty = {**STY, "G100_gate_up3ns": (P10[6], "p"), "G100_gate_up5ns": (P10[5], "H")}
    lab = {**LAB, "G100_gate": "100 ps gate, edge +2.3 ns", "G100_gate_up3ns": "100 ps gate, edge +3.3 ns *", "G100_gate_up5ns": "100 ps gate, edge +5.3 ns *"}
    fig = canvas(W, 7.6); w = 5.52
    axs = [rect(fig, 0.52, b, w, 1.93) for b in (5.0 - 0.05, 2.97 - 0.05)]
    for ax, wp in zip(axs, ("all", "WP2")):
        for k, c in enumerate(ser):
            col, mk = sty[c]; dx = (k - 3.5) * 0.1; pts = []; pub = f"{c}|full-LRT" in B
            for i, b in enumerate(("< 0.25 ns", "0.25-0.5 ns", "0.5-1 ns", "1-2 ns")):
                e = None if pub else N["bins"][b]["eff"][c][wp]; pts.append((i, trip(B[f"{c}|full-LRT"][wp]["delay_first_hit_ns"][i]["eff"]) if pub else (e["eff"], *e["boot"]), e))
            for i, b in ((4, ">= 2 ns"), (5.6, ">= 1 ns")):
                e = N["bins"][b]["eff"][c][wp]; pts.append((i, (e["eff"], *e["boot"]), e))
            for i, v, e in pts:
                zero = e is not None and e["k"] == 0; lo, hi = (0.0, e["cp"][1]) if zero else v[1:]
                ax.errorbar(i + dx, v[0], yerr=[[max(v[0] - lo, 0)], [max(hi - v[0], 0)]], color=col, marker=mk, ms=5.2 if zero else (4.0 if mk != "*" else 5.5), mfc="white" if zero else col, mew=1.2 if zero else 0.7, ls="none", lw=0.9, zorder=5 if zero else 3)
        ax.axvline(4.8, color="0.6", lw=0.7); ax.axhline(0, color="0.75", lw=0.5, zorder=0); ax.xaxis.set_minor_locator(NOX()); ax.set_xlim(-0.55, 6.15); ax.set_ylim(-0.05, 1.12)
        n2, n1 = N["bins"][">= 2 ns"], N["bins"][">= 1 ns"]; nn = [r["n"] for r in B["S0|full-LRT"][wp]["delay_first_hit_ns"]]
        ax.set_xticks([0, 1, 2, 3, 4, 5.6], [f"{t} ({n})" for t, n in zip(("< 0.25", "0.25–0.5", "0.5–1", "1–2"), nn)] + [rf"$\geq$ 2 ({n2['n']})" + f"\n{n2['windows']} events", rf"all $\geq$ 1 ({n1['n']})" + f"\n{n1['windows']} events"])
        ax.tick_params(labelbottom=wp == "WP2"); ax.text(0.775 if wp == "WP2" else 0.985, 0.955 if wp == "WP2" else 0.12, F.PT_NAME[wp], transform=ax.transAxes, ha="right", va="top", fontsize=T1); ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    ax.set_xlabel("arrival residual of closest hit [ns] (particles)", loc="left")
    ax = rect(fig, 1.55, 0.40, W - 1.55 - 0.06, 1.80); fig.data_axis[ax] = "x"; gs = ["G100_gate", "G100_gate_up3ns", "G100_gate_up5ns", "S3b", "S4", "S5"]
    KEY = (("all", "o", "black", "all candidates"), ("WP2", "s", P10[0], "WP2"), ("frontier5", "^", P10[2], r"displaced fake rate $\leq$ 5%"))
    for i, (q, mk, col, _) in enumerate(KEY):
        for k, c in enumerate(gs):
            for src, mfc, dy in ((N["pairs"], col, 0.0), (T["pairs"], "white", 0.12)):
                v = src.get(f"{c} - S0_gate")
                if v:
                    v = v[q]; ax.errorbar(100 * v[0], k + (i - 1) * 0.29 + dy, xerr=[[100 * (v[0] - v[1])], [100 * (v[2] - v[0])]], marker=mk, ms=3.6, color=col, mfc=mfc, ls="none", lw=0.8)
    ax.axvline(0, color="0.4", lw=0.7, ls="--"); ax.set_yticks(range(6), [lab[c] for c in gs], fontsize=T0); ax.tick_params(axis="y", which="both", left=False, right=False); ax.yaxis.set_minor_locator(NOX())
    ax.set_ylim(5.6, -0.6); ax.set_xlabel("efficiency minus time gate [pp], paired", loc="right")
    ax.legend(handles=[Line2D([], [], marker=m, color=c, ls="none", ms=4, label=t) for _, m, c, t in KEY] + [Line2D([], [], marker="o", color="0.3", ls="none", ms=4, label="slow particles"), Line2D([], [], marker="o", mfc="white", mec="0.3", ls="none", ms=4, label="main sample")], loc="upper right")
    fig.legend(handles=[Line2D([], [], color=sty[c][0], marker=sty[c][1], ls="none", ms=4.6, label=lab[c]) for c in ser], loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1 - 0.19 / 7.6)); header(fig, axs[0], axs[0], dy=99)
    return fig


@figure("P2_4_counts_cpu")
def counts_cpu():
    S = "test"; cs = F.LADDER4; T = F.TIMING["controls"]; x = np.arange(len(cs)); C = json.loads((ROOT / "outputs/phase2_exploratory/b2_cpu_seconds/b2_summary.json").read_text())
    fig = canvas(W, 7.55); l, w, h = 0.55, 5.49, 1.50; b0 = 2.68
    axs = [rect(fig, l, b0 + i * (h + 0.06), w, h) for i in (2, 1, 0)]; ax = axs[0]
    for q, lab, col, mk in (("n_triplets", "triplets", P10[0], "o"), ("n_candidates", "candidates before ambiguity resolution", P10[1], "s"), ("n_kept", "kept candidates", P10[2], "D")):
        ax.plot(x, [F.ctl(S, c)["counts_per_window_mean"][q] for c in cs], marker=mk, color=col, ls="none", ms=4.5, label=lab)
    ax.set_yscale("log"); ax.set_ylabel("count per window", loc="top"); lo, hi = ax.get_ylim(); ax.set_ylim(lo / 2, hi * 20); ax.legend(loc="upper right", ncol=3)
    ax = axs[1]; bot = np.zeros(len(cs))
    for q, lab, col in (("emit", "triplet emission", P10[0]), ("chain+ambiguity", "cellular automaton + ambiguity resolution", P10[1])):
        v = np.array([T[c]["s_per_window_mean"][q] for c in cs]); ax.bar(x, v, 0.62, bottom=bot, color=col, label=lab); bot += v
    ax.set_ylabel("wall time [s]", loc="top"); ax.set_ylim(0, bot.max() * 1.18); ax.legend(loc="upper right")
    ax = axs[2]
    for ref, mk, col, off in (("S0", "o", P10[8], -0.17), ("S0_gate", "s", "black", 0.13)):
        for q, mfc, d in (("total", col, 0.0), ("n_kept", "white", 0.13)):
            v = np.array([trip(T[c].get(f"multiple_X_over_{ref}", {}).get(q)) for c in cs])
            points(ax, x + off + d, v, col, mk, ms=4, mfc=mfc, mew=0.9, label=f"{'wall time' if q == 'total' else 'kept candidates'} / {LAB[ref]}")
    ax.axhline(1, color="0.4", ls="--", lw=0.7); ax.set_yscale("log"); ax.set_ylabel("ratio to baseline", loc="top"); ax.set_ylim(0.022, 5); ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"]); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.legend(loc="lower left", ncol=2)
    for a in axs:
        a.set_xticks(x, [STACK[c] for c in cs], fontsize=T0); a.xaxis.set_minor_locator(NOX()); a.set_xlim(-0.6, len(cs) - 0.4); a.tick_params(axis="x", which="both", labelbottom=a is ax)
    c2 = C["controls_order"]; y = np.arange(len(c2)); w2 = 2.42; a1, a2 = rect(fig, l, 0.45, w2, 1.52), rect(fig, W - 0.06 - w2, 0.45, w2, 1.52); bot = np.zeros(len(c2))
    for q, lab, col in (("emit", "triplet emission", P10[0]), ("chain+finish", "automaton, ambiguity, fit", P10[1])):
        v = np.array([C["controls"][c]["t1"]["cpu_stage_mean"][q] for c in c2]); a1.bar(y, v, 0.62, bottom=bot, color=col, label=lab); bot += v
    a1.set_ylabel("CPU time, 1 thread [s]", loc="top"); a1.set_ylim(0, bot.max() * 1.55); a1.legend(loc="upper right")
    for k, (q, lab, mk, col) in enumerate((("wall16_published", "wall time, 16 threads", "o", P10[8]), ("cpu16", "CPU time, 16 threads", "^", P10[4]), ("cpu1", "CPU time, 1 thread", "D", P10[2]))):
        points(a2, y + (k - 1) * 0.2, np.array([C["controls"][c]["S0_over_X"][q] for c in c2]), col, mk, ms=4, label=lab)
    a2.set_yscale("log"); a2.set_ylim(0.8, 25); a2.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); a2.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()); a2.axhline(1, color="0.4", ls="--", lw=0.7)
    a2.set_ylabel("no timing / scenario", loc="top"); a2.legend(loc="upper left")
    for a in (a1, a2):
        a.set_xticks(y, [STACK[c] for c in c2], fontsize=T0); a.xaxis.set_minor_locator(NOX()); a.set_xlim(-0.6, len(c2) - 0.4)
    header(fig, axs[0], axs[0])
    return fig


# ------------------------------------------------------------------------------------------------ checks
def all_axes(fig):
    return [b for a in fig.axes for b in (a, *a.child_axes)]


def texts(fig):
    """(text artist, owner axes) of everything that is drawn."""
    out = [(t, None) for t in fig.texts] + [(t, None) for g in fig.legends for t in g.get_texts()]
    for a in all_axes(fig):
        out += [(t, a) for t in [*a.texts, a.title, a.xaxis.label, a.yaxis.label, a.xaxis.offsetText, a.yaxis.offsetText]]
        if a.get_legend():
            out += [(t, a) for t in a.get_legend().get_texts()]
        for ax in (a.xaxis, a.yaxis):
            for k in ax._update_ticks():
                out += [(t, a) for t in (k.label1, k.label2) if t.get_visible()]
    return [(t, a) for t, a in out if t.get_visible() and t.get_text().strip()]


def marks(ax):
    """Display positions of the drawn data: marker centres, densely sampled bars, steps and error bars."""
    P = []
    for ln in ax.lines:
        if ln.get_transform() == ax.transData and len(ln.get_xdata()):
            p = ln.get_transform().transform(np.c_[np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)]); p = p[np.isfinite(p).all(1)]
            if ln.get_marker() in (None, "None", "", " ") and len(p) > 1:
                q = np.repeat(p, 2, 0); q = np.c_[q[1:, 0], q[:-1, 1]]            # steps-post
                p = np.concatenate([np.linspace(a, b, 40) for a, b in zip(q[:-1], q[1:])])
            P.append(p)
    for c in ax.collections:
        if hasattr(c, "get_segments"):
            P += [np.linspace(*ax.transData.transform(s[[0, -1]]), 30) for s in c.get_segments() if len(s) > 1 and np.isfinite(s).all()]
    for r in ax.patches:
        if isinstance(r, mpl.patches.Rectangle):
            b = r.get_window_extent(); g = np.meshgrid(np.linspace(b.x0, b.x1, 8), np.linspace(b.y0, b.y1, 30)); P.append(np.c_[g[0].ravel(), g[1].ravel()])
        elif hasattr(r, "get_data"):
            d = r.get_data(); p = ax.transData.transform(np.c_[np.repeat(d.edges, 2)[1:-1], np.repeat(d.values, 2)]); P.append(np.concatenate([np.linspace(a, b, 40) for a, b in zip(p[:-1], p[1:])]))
    p = np.concatenate(P) if P else np.zeros((0, 2)); b = ax.get_window_extent()
    return p[(p[:, 0] >= b.x0) & (p[:, 0] <= b.x1) & (p[:, 1] >= b.y0) & (p[:, 1] <= b.y1)]


def audit(fig, name):
    """List of layout problems (72 dpi: 1 px = 1 pt)."""
    fig.set_dpi(72); fig.canvas.draw(); R = fig.canvas.get_renderer(); bad = []; W_, H_ = fig.bbox.width, fig.bbox.height; tx = [(t, a, t.get_window_extent(R)) for t, a in texts(fig)]
    lbl = lambda t: repr(t.get_text().replace("\n", " ")[:38])
    for t, a, b in tx:
        if t.get_fontsize() < T0 - 1e-6:
            bad.append(f"font {t.get_fontsize():.1f} pt: {lbl(t)}")
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W_ or b.y1 > H_:
            bad.append(f"outside the canvas: {lbl(t)} {b.x0:.1f} {b.y0:.1f} {b.x1 - W_:.1f} {b.y1 - H_:.1f}")
    for i, (t, a, b) in enumerate(tx):
        for u, c, d in tx[i + 1:]:
            if min(b.x1, d.x1) - max(b.x0, d.x0) > 0.3 and min(b.y1, d.y1) - max(b.y0, d.y0) > 1.0:
                bad.append(f"text on text: {lbl(t)} / {lbl(u)}")
        for c in fig.axes:
            f = c.get_window_extent()
            inside = b.x0 >= f.x0 and b.x1 <= f.x1 and b.y0 >= f.y0 and b.y1 <= f.y1
            if not inside and min(b.x1, f.x1) - max(b.x0, f.x0) > 0.5 and min(b.y1, f.y1) - max(b.y0, f.y0) > 0.5:
                bad.append(f"text on a frame: {lbl(t)}")
        for ln in a.lines if a else ():                      # reference lines (light bin edges are allowed behind text)
            if ln.get_transform() != a.transData and mpl.colors.to_rgb(ln.get_color())[0] < 0.84 and len(ln.get_xdata()) == 2:
                p = ln.get_transform().transform(np.c_[ln.get_xdata(), ln.get_ydata()]); lo, hi = p.min(0), p.max(0)
                if t in a.texts and min(b.x1, hi[0]) >= max(b.x0, lo[0]) and min(b.y1, hi[1]) >= max(b.y0, lo[1]):
                    bad.append(f"reference line through {lbl(t)}")
    for a in all_axes(fig):
        m = marks(a); box = [(lbl(t), b) for t, o, b in tx if o is a and t in a.texts] + ([("legend", a.get_legend().get_window_extent(R))] if a.get_legend() else []) + [("inset", c.get_window_extent()) for c in a.child_axes]
        for n, b in box:
            k = ((m[:, 0] > b.x0 - 1) & (m[:, 0] < b.x1 + 1) & (m[:, 1] > b.y0 - 1) & (m[:, 1] < b.y1 + 1)).sum()
            if k:
                bad.append(f"{n} covers data ({k} sample points)")
        for i, (n, b) in enumerate(box):
            for q, d in box[i + 1:]:
                if min(b.x1, d.x1) - max(b.x0, d.x0) > 0.5 and min(b.y1, d.y1) - max(b.y0, d.y0) > 0.5:
                    bad.append(f"{n} on {q}")
    return bad


def numbers(fig, xaxis=()):
    """Sorted data values of a figure: markers, intervals, steps, bars and bands (value axis; frontiers and scatter plots: both)."""
    X, Y = [], []
    for i, a in enumerate(all_axes(fig)):
        isx = a in xaxis or i in xaxis; vx, vy = [], []
        for ln in a.lines:
            if ln.get_transform() == a.transData:
                vx.append(np.asarray(ln.get_xdata(), float)); vy.append(np.asarray(ln.get_ydata(), float))
        for c in a.collections:
            if hasattr(c, "get_segments"):
                s = [q for q in c.get_segments() if len(q)]
                vx += [q[:, 0] for q in s]; vy += [q[:, 1] for q in s]
            elif c.get_paths() and not isinstance(c, mpl.collections.PathCollection):
                vx += [p.vertices[:, 0] for p in c.get_paths()]; vy += [p.vertices[:, 1] for p in c.get_paths()]
        for r in a.patches:
            if isinstance(r, mpl.patches.Rectangle):
                vy.append(np.array([r.get_y(), r.get_height()]))
            elif hasattr(r, "get_data"):
                d = r.get_data(); vx.append(np.asarray(d.edges, float)); vy.append(np.asarray(d.values, float))
        (X if isx else Y).extend(vx if isx else vy)
        if not isx:
            X.extend(v for v in vx if False)
        a._xy = (vx, vy)
    f = lambda v: np.sort((lambda q: q[np.isfinite(q)])(np.concatenate(v))) if v else np.zeros(0)
    return f(X), f(Y), f([v for a in all_axes(fig) for v in a._xy[0]])


BOTH = ("P1_3_robustness", "P1_4_tof_bias", "P2_2_frontiers")       # figures whose x values are data as well


def verify():
    """Run the archived scripts with savefig replaced (nothing is written) and compare the plotted numbers."""
    old = {}
    keep, close = mpl.figure.Figure.savefig, plt.close
    mpl.figure.Figure.savefig = lambda self, p, **k: old.setdefault(Path(p).stem, self); plt.close = lambda *a: None
    try:
        new = {n: f() for n, f in FIGS.items()}
        with mpl.rc_context({"figure.max_open_warning": 0}), contextlib.redirect_stdout(io.StringIO()):      # the archived code reports files it does not write here
            src = ROOT / "scripts/phase2_exploratory/r5_figures_p1.py"
            exec(compile(src.read_text(encoding="utf-8"), str(src), "exec"), {"__file__": str(src), "__name__": "archived"})
            for f in Q.ALL.values():
                f()
    finally:
        mpl.figure.Figure.savefig, plt.close = keep, close
    ok = True
    for n, fig in new.items():
        o = numbers(old[n], {2} if n == "P2_3_slow_llp" else ()); a = numbers(fig, set(fig.data_axis)); use = (0, 1, 2) if n in BOTH else (0, 1)
        same = all(len(a[i]) == len(o[i]) and np.allclose(a[i], o[i], rtol=1e-12, atol=1e-12) for i in use); ok &= same
        bad = audit(fig, n); ok &= not bad; buf = io.BytesIO(); fig.set_dpi(100); fig.savefig(buf, format="pdf", metadata={"CreationDate": None})
        if not (OUT / f"{n}.pdf").exists() or buf.getvalue() != (OUT / f"{n}.pdf").read_bytes():
            bad.append("the file in paper/figures is not the output of this script"); ok = False
        for b in bad:
            print("   ", n, b)
        print(f"{n:24s} {'identical' if same else 'DIFFERENT'}: {sum(len(a[i]) for i in use)} plotted numbers" + ("" if same else f"  {[(len(a[i]), len(o[i])) for i in use]}"))
    return ok


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--verify" in sys.argv:
        sys.exit(not verify())
    err = 0
    for n in sys.argv[1:] or FIGS:
        fig = FIGS[n](); bad = audit(fig, n); err += len(bad)
        fig.savefig(OUT / f"{n}.pdf", metadata={"CreationDate": None}); print(f"{n}.pdf", *fig.get_size_inches(), "in", "ok" if not bad else "")
        for b in bad:
            print("   ", b)
        plt.close(fig)
    sys.exit(bool(err))
