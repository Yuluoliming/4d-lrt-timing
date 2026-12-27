"""Phase 2 figures P2-1 ... P2-4 -> outputs/phase2/figures/ (vector .pdf + 300 dpi .png).

Inputs: outputs/phase2/phase2_metrics_body.json (p24_analysis.py), outputs/phase2/phase2_timing.json (p24_timing.py).
Style: .agents/skills/hep-plotting/SKILL.md as in Phase 1 (Petroff colours, ticks in, 0.8 pt frames, "ODD ColliderML
simulation" + "sqrt(s) = 14 TeV, B = 3 T", never a CMS label, no internal code names).
  P2-1  efficiency vs |d0| and production radius (all candidates / WP1 / WP2), and by species (pi / K / p)
  P2-2  efficiency vs displaced fake, total fake and duplicate rate frontiers; k = 3, 4, 5; ttbar prompt anchors vs ACTS
  P2-3  slow LLP (m_s = 60 GeV, c tau = 500 mm): efficiency vs first-hit arrival delay; gains over the gate-only baseline
  P2-4  candidate counts and CPU time ladder (emit / CA + ambiguity / fit), multiples vs no timing and vs gate only
Env (dry runs only): P24_BODY, P24_TIMING, P24_FIG.  Usage: python -I scripts/phase2/p24_figures.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401  (MPLCONFIGDIR on E:)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import mplhep as hep  # noqa: E402

hep.style.use("CMS")   # typography and ticks only; never a CMS label
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 9.5, "legend.frameon": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
                     "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3})
P10 = ["#3f90da", "#ffa90d", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
BODY = json.loads(Path(os.environ.get("P24_BODY", ROOT / "outputs/phase2/phase2_metrics_body.json")).read_text())
TPATH = Path(os.environ.get("P24_TIMING", ROOT / "outputs/phase2/phase2_timing.json"))
TIMING = json.loads(TPATH.read_text()) if TPATH.exists() else None
FIG = Path(os.environ.get("P24_FIG", ROOT / "outputs/phase2/figures"))
FIG.mkdir(parents=True, exist_ok=True)
PRE = json.loads((ROOT / "configs/prereg_phase2_v1.json").read_text(encoding="utf-8"))
WP = PRE["chainer"]["working_points"]
RIGHT = r"$\sqrt{s}$ = 14 TeV, $B$ = 3 T"
WRITTEN = []

# readable scenario labels and fixed colours / markers (same control = same style in every figure)
LAB = {"S0": "no timing", "S0_true_along": "no timing, true strip position", "S0_gate": "per-hit time gate only",
       "S2_50": "pixels 50 ps", "S3b": "pixels 50 ps + strips 1 ns", "S3a": "pixels 50 ps + short strips 0.5 ns",
       "S4": "100 ps everywhere", "S5_center": "30 ps everywhere, strip centre", "S5": "30 ps everywhere",
       "P50_gate": "pixel 50 ps pairs + gate", "G100_gate": "per-hit gate at 100 ps", "S3b_gate": "pixels 50 ps + strips 1 ns pairs + gate",
       "S0_hw2": r"ideal window $[-1, +2]$ ns"}
STY = {"S0": (P10[8], "o"), "S0_true_along": (P10[3], "v"), "S0_gate": ("black", "s"), "S2_50": (P10[1], "^"),
       "S3b": (P10[0], "D"), "S3a": (P10[9], "<"), "S4": (P10[4], "P"), "S5_center": (P10[5], ">"), "S5": (P10[2], "*"),
       "P50_gate": (P10[6], "X"), "G100_gate": (P10[7], "h"), "S3b_gate": (P10[0], "d"), "S0_hw2": (P10[3], "8")}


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


def trip(x):
    return (np.nan, np.nan, np.nan) if x is None else tuple(np.nan if v is None else float(v) for v in x)


def yerr(v, lo, hi):
    v, lo, hi = (np.asarray(a, float) for a in (v, lo, hi))
    return [np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)]


def ctl(set_name, c, run="full-LRT"):
    return BODY.get(set_name, {}).get("controls", {}).get(c, {}).get(run)


def sample_label(set_name):
    n = BODY[set_name]["n_windows"]
    if set_name == "slow":
        return rf"slow LLP $m_s$ = 60 GeV, $c\tau$ = 500 mm + $\langle\mu\rangle$ = 200, {n} windows"
    return rf"$H\to ss$, $m_s$ = 55 GeV, $c\tau$ = 100 mm + $\langle\mu\rangle$ = 200, {n} windows"


def bin_labels(rows, unit=""):
    out = []
    for r in rows:
        lo, hi = r["lo"], r["hi"]
        if lo == "-inf":
            out.append(f"< {hi:g}")
        elif hi == "inf":
            out.append(f"> {lo:g}")
        else:
            out.append(f"{lo:g}–{hi:g}")
    return out


PT_NAME = {"all": "all candidates", "WP1": rf"WP1 ($\geq${WP['WP1']['min_hits']} hits, $\chi^2$/ndf < {WP['WP1']['chi2ndf_max']:g})",
           "WP2": rf"WP2 ($\geq${WP['WP2']['min_hits']} hits, $\chi^2$/ndf < {WP['WP2']['chi2ndf_max']:g})"}


# ======================================================================== P2-1
def p2_1():
    S = "test"
    ser = [c for c in ("S0", "S0_true_along", "S0_gate", "S2_50", "S3b", "S4", "S5") if f"{c}|full-LRT" in BODY[S]["truth_bins"]]
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.2), sharey=True, gridspec_kw={"hspace": 0.32, "wspace": 0.12})
    for i, (var, xl) in enumerate((("abs_d0", r"true $|d_0|$ [mm]"), ("r_prod", r"true production radius $r_{\mathrm{prod}}$ [mm]"))):
        for j, pt in enumerate(("all", "WP1", "WP2")):
            ax = axs[i, j]
            for k, c in enumerate(ser):
                rows = BODY[S]["truth_bins"][f"{c}|full-LRT"][pt][var]
                v = np.array([trip(r["eff"]) for r in rows])
                x = np.arange(len(rows)) + (k - (len(ser) - 1) / 2) * 0.085
                col, mk = STY[c]
                ax.errorbar(x, v[:, 0], yerr=yerr(*v.T), color=col, marker=mk, ms=6, ls="none", lw=1.0, label=LAB[c])
            ax.set_xticks(np.arange(len(rows)), bin_labels(rows), fontsize=10)
            ax.set_xlim(-0.55, len(rows) - 0.45)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel(xl, loc="right", fontsize=12)
            ax.set_ylim(0, 1.12)
            ax.text(0.03, 0.96, PT_NAME[pt], transform=ax.transAxes, ha="left", va="top", fontsize=10.5)
            if j == 0:
                ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    n_den = BODY[S]["denominators"]["full"]
    axs[0, 0].legend(loc="lower left", ncol=1, fontsize=9, handletextpad=0.3)
    fig.text(0.5, 0.005, sample_label(S) + rf"; denominator: {n_den} charged $s$ daughters, $p_T$ > 1 GeV, "
             r"$r_{\mathrm{prod}}$ $\leq$ 260 mm, $\geq$ 5 layers; 95% bootstrap intervals", ha="center", va="bottom", fontsize=10)
    header(fig=fig, y=0.905, x0=0.125, x1=0.9)
    save(fig, "P2_1_eff_vs_d0_rprod")

    # species
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True, gridspec_kw={"wspace": 0.06})
    for j, pt in enumerate(("all", "WP1", "WP2")):
        ax = axs[j]
        for k, c in enumerate(ser):
            sp = BODY[S]["truth_bins"][f"{c}|full-LRT"][pt]["species"][:3]
            v = np.array([trip(r["eff"]) for r in sp])
            x = np.arange(3) + (k - (len(ser) - 1) / 2) * 0.1
            col, mk = STY[c]
            ax.errorbar(x, v[:, 0], yerr=yerr(*v.T), color=col, marker=mk, ms=6, ls="none", lw=1.0, label=LAB[c])
        nn = [r["n"] for r in BODY[S]["truth_bins"][f"{ser[0]}|full-LRT"][pt]["species"][:3]]
        ax.set_xticks(range(3), [rf"$\pi^\pm$ ({nn[0]})", rf"$K^\pm$ ({nn[1]})", rf"$p, \bar p$ ({nn[2]})"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 1.12)
        ax.text(0.03, 0.96, PT_NAME[pt], transform=ax.transAxes, ha="left", va="top", fontsize=10.5)
        ax.set_xlabel("true species (particles)", loc="right", fontsize=12)
    axs[0].set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    axs[0].legend(loc="lower left", fontsize=9, handletextpad=0.3)
    fig.text(0.5, -0.06, sample_label(S) + "; 95% bootstrap intervals", ha="center", va="bottom", fontsize=10)
    header(fig=fig, y=0.9, x0=0.125, x1=0.9)
    save(fig, "P2_1_eff_by_species")


# ======================================================================== P2-2
def frontier_xy(o, xkey, pur="pur50", den="full"):
    pts = []
    for r in o["frontier"]:
        d = r[pur][den]
        pts.append((trip(d[xkey])[0], trip(d["eff"])[0], r["min_hits"], r["chi2ndf_max"]))
    pts = [p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1])]
    pts.sort(key=lambda p: (p[0], -p[1]))
    par, best = [], -1.0
    for p in pts:
        if p[1] > best:
            par.append(p); best = p[1]
    return np.array(pts, dtype=object), par


def panel_xs(o, xkey, pur="pur50", wps=True):
    """Every x value a frontier panel will draw for one control (grid points and WP markers)."""
    pts, _ = frontier_xy(o, xkey, pur)
    xs = [float(x) for x in pts[:, 0]] if len(pts) else []
    if wps:
        xs += [trip(o["points"][w][pur]["full"][xkey])[0] for w in ("WP1", "WP2")]
    return [x for x in xs if np.isfinite(x)]


def zero_floor(xs):
    """x position for a rate of exactly 0 on a log axis: half a decade below the smallest positive value (None if no 0)."""
    xs = np.asarray(xs, float)
    if not (xs <= 0).any():
        return None
    pos = xs[xs > 0]
    return (pos.min() if len(pos) else 1e-3) / 10 ** 0.5


def mark_floor(ax, floor):
    if floor is None:
        return
    ax.axvline(floor, color="0.55", ls="--", lw=0.8, zorder=0)
    ax.text(floor * 1.12, 0.985, "rate = 0", rotation=90, color="0.45", fontsize=8.5, ha="left", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(left=floor / 10 ** 0.25)


def draw_frontier(ax, o, xkey, col, mk, lab, ls="-", pur="pur50", wps=True, faint=True, floor=None):
    def fx(x):
        x = np.asarray(x, float)
        return np.where(x <= 0, floor, x) if floor is not None else x
    pts, par = frontier_xy(o, xkey, pur)
    if faint and len(pts):
        ax.plot(fx(pts[:, 0].astype(float)), pts[:, 1].astype(float), ls="none", marker=mk, ms=3.5, color=col, alpha=0.25)
    if par:
        p = np.array([q[:2] for q in par], float)
        ax.plot(fx(p[:, 0]), p[:, 1], ls=ls, color=col, lw=1.4, label=lab, drawstyle="steps-post")
    if wps:
        for w, m2 in (("WP1", "s"), ("WP2", "D")):
            d = o["points"][w][pur]["full"]
            ax.plot(fx(trip(d[xkey])[0]), trip(d["eff"])[0], marker=m2, ms=8, mfc="white", mec=col, mew=1.6, ls="none")


def p2_2():
    S = "test"
    ladder = [c for c in ("S0", "S0_gate", "S2_50", "S3b", "S4", "S5") if ctl(S, c)]
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 10.0), gridspec_kw={"hspace": 0.34, "wspace": 0.24})
    panels = ((axs[0, 0], "displaced_fake", "pur50", r"displaced fake rate (reco $|d_0|$ > 3 mm)"),
              (axs[0, 1], "fake", "pur50", "total fake rate"),
              (axs[0, 2], "dup", "pur50", "duplicate rate"),
              (axs[1, 0], "displaced_fake", "pur75", r"displaced fake rate (reco $|d_0|$ > 3 mm), purity $\geq$ 0.75"))
    for ax, xk, pur, xl in panels:
        ax.set_xscale("log")
        floor = zero_floor([x for c in ladder for x in panel_xs(ctl(S, c), xk, pur)])
        for c in ladder:
            col, mk = STY[c]
            draw_frontier(ax, ctl(S, c), xk, col, mk, LAB[c], pur=pur, floor=floor)
        mark_floor(ax, floor)
        ax.set_xlabel(xl, loc="right", fontsize=12)
        ax.set_ylabel(rf"efficiency (purity $\geq$ {0.5 if pur == 'pur50' else 0.75:g})", loc="top")
        ax.set_ylim(0, 1.0)
    axs[0, 0].axvline(0.05, color="0.4", ls=":", lw=1.0)
    axs[0, 0].text(0.056, 0.985, "5%", color="0.4", fontsize=9, va="top", transform=axs[0, 0].get_xaxis_transform())
    h = [Line2D([], [], color=STY[c][0], lw=1.4, label=LAB[c]) for c in ladder]
    h += [Line2D([], [], marker="s", mfc="white", mec="k", ls="none", ms=8, label=PT_NAME["WP1"]),
          Line2D([], [], marker="D", mfc="white", mec="k", ls="none", ms=8, label=PT_NAME["WP2"]),
          Line2D([], [], marker="o", color="k", alpha=0.3, ls="none", ms=4, label="grid points (hits x $\\chi^2$/ndf)")]
    axs[0, 0].legend(handles=h, loc="lower left", fontsize=8.3, handletextpad=0.4, frameon=True, facecolor="white",
                     edgecolor="none", framealpha=1.0, bbox_to_anchor=(0.05, 0.0), ncol=2, columnspacing=0.8,
                     handlelength=1.6, borderaxespad=0.2)
    # k = 3, 4, 5
    ax = axs[1, 1]
    ax.set_xscale("log")
    kc = [(base, ls, base if kk is None else f"{base}_k{kk}") for base in ("S3b", "S4", "S5")
          for kk, ls in ((None, "-"), ("4.0", "--"), ("5.0", ":"))]
    kc = [t for t in kc if ctl(S, t[2])]
    floor = zero_floor([x for _, _, c in kc for x in panel_xs(ctl(S, c), "displaced_fake", wps=False)])
    for base, ls, c in kc:
        draw_frontier(ax, ctl(S, c), "displaced_fake", STY[base][0], STY[base][1], None, ls=ls, wps=False, faint=False, floor=floor)
    mark_floor(ax, floor)
    h = [Line2D([], [], color=STY[b][0], lw=1.4, label=LAB[b]) for b in ("S3b", "S4", "S5") if ctl(S, b)]
    h += [Line2D([], [], color="k", ls=ls, lw=1.4, label=rf"pair window $k$ = {k}$\sigma$") for k, ls in ((3, "-"), (4, "--"), (5, ":"))]
    ax.legend(handles=h, loc="lower right", fontsize=8.5)
    ax.set_xscale("log"); ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"displaced fake rate (reco $|d_0|$ > 3 mm)", loc="right", fontsize=12)
    ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    # ttbar prompt anchors
    ax = axs[1, 2]
    T = BODY.get("ttbar")
    if T:
        for c, o in T["controls"].items():
            col, mk = STY.get(c, ("k", "o"))
            for pt, mfc, fs in (("all", "none", "full"), ("WP1", col, "full"), ("WP1_pt_d0", col, "left")):
                d = o[pt]["pur50"]
                ax.errorbar(trip(d["fake"])[0], trip(d["eff"])[0], xerr=[[trip(d["fake"])[0] - trip(d["fake"])[1]], [trip(d["fake"])[2] - trip(d["fake"])[0]]],
                            yerr=[[trip(d["eff"])[0] - trip(d["eff"])[1]], [trip(d["eff"])[2] - trip(d["eff"])[0]]],
                            marker=mk, ms=7, mfc=mfc, mec=col, color=col, ls="none", lw=0.9, fillstyle=fs)
        a = T["acts_ckf"]["pt_gt1_absd0_lt3"]["pur50"]
        ax.plot(trip(a["fake"])[0], trip(a["eff"])[0], marker="*", ms=16, color="k", ls="none")
        h = [Line2D([], [], color=STY.get(c, ("k", "o"))[0], marker=STY.get(c, ("k", "o"))[1], ls="none", label=LAB.get(c, c))
             for c in T["controls"]]
        h += [Line2D([], [], marker="o", mfc="none", mec="k", ls="none", label="all candidates"),
              Line2D([], [], marker="o", color="k", ls="none", label="WP1"),
              Line2D([], [], marker="o", color="k", fillstyle="left", ls="none", label=r"WP1, $p_T$ > 1 GeV, $|d_0|$ < 3 mm"),
              Line2D([], [], marker="*", color="k", ms=12, ls="none", label=r"ACTS CKF ($p_T$ > 1 GeV, $|d_0|$ < 3 mm)")]
        ax.legend(handles=h, loc="lower left", fontsize=8.0, ncol=1)
        ax.set_xscale("log"); ax.set_ylim(0.5, 1.02)
        ax.set_xlabel("total fake rate", loc="right", fontsize=12)
        ax.set_ylabel(r"prompt efficiency (purity $\geq$ 0.5)", loc="top")
        ax.text(0.03, 0.97, rf"$t\bar t$ + $\langle\mu\rangle$ = 200, {T['n_events']} events", transform=ax.transAxes,
                ha="left", va="top", fontsize=10)
    fig.text(0.5, 0.02, sample_label(S) + r" (except $t\bar t$ panel); efficiency denominator as in P2-1; fake = candidates "
             r"with purity below threshold; a rate of exactly 0 is drawn on the dashed 'rate = 0' line", ha="center", va="bottom",
             fontsize=10)
    header(fig=fig, y=0.9, x0=0.125, x1=0.9)
    save(fig, "P2_2_frontiers")


# ======================================================================== P2-3
def p2_3():
    S = "slow"
    if S not in BODY:
        return
    ser = [c for c in ("S0", "S0_gate", "G100_gate", "P50_gate", "S3b", "S4", "S5_center", "S5") if f"{c}|full-LRT" in BODY[S]["truth_bins"]]
    fig, axs = plt.subplots(1, 3, figsize=(18.0, 5.4), gridspec_kw={"wspace": 0.2, "width_ratios": [1, 1, 1.0]})
    for j, pt in enumerate(("all", "WP1")):
        ax = axs[j]
        for k, c in enumerate(ser):
            rows = BODY[S]["truth_bins"][f"{c}|full-LRT"][pt]["delay_first_hit_ns"]
            v = np.array([trip(r["eff"]) for r in rows])
            x = np.arange(len(rows)) + (k - (len(ser) - 1) / 2) * 0.08
            col, mk = STY[c]
            ax.errorbar(x, v[:, 0], yerr=yerr(*v.T), color=col, marker=mk, ms=6, ls="none", lw=1.0, label=LAB[c])
        nn = [r["n"] for r in rows]
        ax.set_xticks(np.arange(len(rows)), [f"{b}\n({n})" for b, n in zip(bin_labels(rows), nn)])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("arrival delay of the first hit [ns] (particles)", loc="right", fontsize=12)
        ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
        ax.set_ylim(0, 1.12)
        ax.text(0.03, 0.96, PT_NAME[pt], transform=ax.transAxes, ha="left", va="top", fontsize=10.5)
    axs[0].legend(loc="lower left", fontsize=8.5, handletextpad=0.3)
    # paired gains over the gate-only baseline: slow LLP (filled) vs main sample (open)
    ax = axs[2]
    gs = [c for c in ser if c not in ("S0", "S0_gate")]
    for i, pt in enumerate(("all", "WP1", "WP2")):
        for k, c in enumerate(gs):
            y = k + (i - 1) * 0.22
            for st, mfc, dy in (("slow", None, 0.0), ("test", "white", 0.07)):
                o = ctl(st, c)
                if not o or "vs_S0_gate" not in o:
                    continue
                d = trip(o["vs_S0_gate"][f"d_eff_{pt}_pur50_full"][:3])
                col = ["black", P10[0], P10[2]][i]
                ax.errorbar(d[0], y + dy, xerr=[[d[0] - d[1]], [d[2] - d[0]]], marker="os^"[i], ms=6, color=col,
                            mfc=mfc or col, ls="none", lw=1.0)
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(range(len(gs)), [LAB[c] for c in gs], fontsize=9.5)
    ax.yaxis.tick_right(); ax.tick_params(axis="y", which="both", left=False)
    ax.set_ylim(-0.6, len(gs) - 0.4)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$ efficiency vs per-hit gate only (paired)", loc="right", fontsize=12)
    h = [Line2D([], [], marker="os^"[i], color=["black", P10[0], P10[2]][i], ls="none", label=PT_NAME[p].split(" (")[0])
         for i, p in enumerate(("all", "WP1", "WP2"))]
    h += [Line2D([], [], marker="o", color="0.3", ls="none", label="slow LLP"),
          Line2D([], [], marker="o", mfc="white", mec="0.3", ls="none", label=r"main $H\to ss$ sample")]
    ax.legend(handles=h, loc="upper right", fontsize=8.5)
    fig.text(0.5, -0.07, sample_label(S) + r"; denominator: charged $s$ daughters, $p_T$ > 1 GeV, $r_{\mathrm{prod}}$ $\leq$ 260 mm, "
             r"$\geq$ 5 layers; 95% bootstrap intervals", ha="center", va="bottom", fontsize=10)
    header(fig=fig, y=0.9, x0=0.125, x1=0.9)
    save(fig, "P2_3_slow_llp")


# ======================================================================== P2-4
LADDER4 = ["S0", "S0_true_along", "S2_50", "S3b", "S3a", "S4", "S5_center", "S5", "S0_gate", "P50_gate", "S3b_gate",
           "G100_gate", "S0_hw2"]
SHORT = {"S0": "no timing", "S0_true_along": "no timing\ntrue pos.", "S2_50": "pixels\n50 ps", "S3b": "pix 50 ps\nstrips 1 ns",
         "S3a": "pix 50 ps\nshort 0.5 ns", "S4": "100 ps\nall", "S5_center": "30 ps all\nstrip centre", "S5": "30 ps\nall",
         "S0_gate": "gate\nonly", "P50_gate": "pix 50 ps\npairs+gate", "S3b_gate": "pix 50/strip 1 ns\npairs+gate", "G100_gate": "gate\n100 ps",
         "S0_hw2": "ideal\nwindow"}


def p2_4():
    S = "test"
    cs = [c for c in LADDER4 if ctl(S, c)]
    fig, axs = plt.subplots(3, 1, figsize=(13.5, 13.0), sharex=True, gridspec_kw={"hspace": 0.08, "height_ratios": [1, 1, 0.9]})
    x = np.arange(len(cs))
    ax = axs[0]
    for q, lab, col, mk in (("n_triplets", "triplets", P10[0], "o"), ("links", "CA links", P10[9], "x"),
                            ("n_candidates", "candidates before ambiguity", P10[1], "s"), ("n_kept", "kept candidates", P10[2], "D")):
        v = [ctl(S, c)["counts_per_window_mean"][q] for c in cs]
        ax.plot(x, v, marker=mk, color=col, ls="none", ms=7, label=lab)
    ax.set_yscale("log"); ax.set_ylabel("per window (mean)", loc="top")
    lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_ / 8, hi_ * 3)
    ax.legend(loc="upper right", ncol=2, fontsize=9.5)
    ax.text(0.01, 0.04, sample_label(S) + ", full detector", transform=ax.transAxes, fontsize=10)
    ax = axs[1]
    if TIMING:
        tc = TIMING["controls"]
        bottom = np.zeros(len(cs))
        for q, lab, col in (("prep", "space points / masks", P10[3]), ("emit", "triplet emission", P10[0]),
                            ("chain+ambiguity", "CA + ambiguity", P10[1]), ("fit", "fit + outlier", P10[2])):
            v = np.array([tc[c]["s_per_window_mean"][q] if c in tc else np.nan for c in cs])
            ax.bar(x, np.nan_to_num(v), 0.62, bottom=bottom, color=col, label=lab, edgecolor="none")
            bottom += np.nan_to_num(v)
        ax.set_ylabel("wall time per window [s]", loc="top")
        ax.set_ylim(0, bottom.max() * 1.3)
        ax.legend(loc="upper right", fontsize=9.5)
        th = sorted({t for c in tc.values() for t in c.get("threads", [16])})
        ax.text(0.01, 0.92, f"single host (x86-64, {th[0] if th else 16} threads), {len(TIMING['windows'])} test windows, "
                "one scenario per process", transform=ax.transAxes, fontsize=10)
        ax = axs[2]
        for ref, mk, col in (("S0", "o", P10[8]), ("S0_gate", "s", "black")):
            for q, ls, mfc in (("total", "none", None), ("n_kept", "none", "white")):
                v = np.array([trip(tc[c].get(f"multiple_X_over_{ref}", {}).get(q)) if c in tc else (np.nan,) * 3 for c in cs])
                off = (-0.15 if ref == "S0" else 0.15) + (0.0 if q == "total" else 0.06)
                ax.errorbar(x + off, v[:, 0], yerr=yerr(*v.T), marker=mk, color=col, mfc=mfc or col, ls="none", ms=6, lw=1.0,
                            label=f"{'wall time' if q == 'total' else 'kept candidates'} / {LAB[ref]}")
        ax.axhline(1, color="0.4", ls="--", lw=0.8)
        ax.set_yscale("log"); ax.set_ylabel("multiple", loc="top")
        ax.set_yticks([0.1, 0.2, 0.3, 0.5, 1, 2, 3], ["0.1", "0.2", "0.3", "0.5", "1", "2", "3"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.legend(loc="lower left", fontsize=9, ncol=2)
    axs[2].set_xticks(x, [SHORT[c] for c in cs], fontsize=9.5)
    axs[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[2].set_xlim(-0.6, len(cs) - 0.4)
    header(ax=axs[0])
    save(fig, "P2_4_counts_cpu")


if __name__ == "__main__":
    for f in (p2_1, p2_2, p2_3, p2_4):
        f()
    (FIG / "figures_written.json").write_text(json.dumps([str(p.relative_to(FIG)) for p in WRITTEN], indent=1))
