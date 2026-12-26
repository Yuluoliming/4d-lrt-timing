"""Final Phase 2 figures (round-5 list A item 6) -> outputs/phase2_r5_polish/figures_final/ (.pdf + 300 dpi .png).

The registered script scripts/phase2/p24_figures.py is imported unchanged for its data access, labels, styles and frontier
helpers; what the review asked to change is redrawn here.  Header: neutral wording, no experiment-style label.
  P2_1_eff_vs_d0_rprod   as published, new header
  P2_1_eff_by_species    note on the WP1 panel (from B1)
  P2_2_frontiers         + no timing with the true strip position; one y range for all panels
  P2_3_slow_llp          0/27 visible with its Clopper-Pearson limit; merged >= 1 ns bin; events per bin; B4 gate edges
  P2_4_counts_cpu        no duplicate series; named ratios; wall time labelled as such; CPU-seconds of B2
Usage: python -I scripts/phase2_exploratory/r5_figures.py [NAME ...]
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase2_r5_polish/figures_final"
os.environ["P24_FIG"] = str(OUT)
sys.path.insert(0, str(ROOT / "scripts/phase2"))
import p24_figures as F  # noqa: E402

np, plt, mpl = F.np, F.plt, F.matplotlib
P10, STY, LAB, RIGHT, Line2D = F.P10, F.STY, dict(F.LAB), F.RIGHT, F.Line2D
HEAD = "OpenDataDetector (ColliderML v1, independent study)"
POL = ROOT / "outputs/phase2_r5_polish"
num = lambda n: json.loads((POL / f"r5_numbers_{n}.json").read_text())
LAB["S0_true_along"] = "no timing, true strip position (2D limit)"


def header(ax=None, fig=None, y=1.01, x0=0.07, x1=0.985):
    put = (lambda x, s, **k: ax.text(x, y, s, transform=ax.transAxes, **k)) if fig is None else (lambda x, s, **k: fig.text(x, y, s, **k))
    a, b = (0.0, 1.0) if fig is None else (x0, x1)
    put(a, HEAD, ha="left", va="bottom", fontsize=12)
    put(b, RIGHT, ha="right", va="bottom", fontsize=11)


F.header = header


def d0_rprod():
    keep = F.save
    F.save = lambda fig, name: keep(fig, name) if name == "P2_1_eff_vs_d0_rprod" else plt.close(fig)
    try:
        F.p2_1()
    finally:
        F.save = keep


def species():
    S = "test"; B = F.BODY[S]["truth_bins"]
    ser = ("S0", "S0_true_along", "S0_gate", "S2_50", "S3b", "S4", "S5")
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, pt in zip(axs, ("all", "WP1", "WP2")):
        for k, c in enumerate(ser):
            sp = B[f"{c}|full-LRT"][pt]["species"][:3]
            v = np.array([F.trip(r["eff"]) for r in sp]); col, mk = STY[c]
            ax.errorbar(np.arange(3) + (k - 3) * 0.1, v[:, 0], yerr=F.yerr(*v.T), color=col, marker=mk, ms=6, ls="none", lw=1.0, label=LAB[c])
        nn = [r["n"] for r in sp]
        ax.set_xticks(range(3), [rf"$\pi^\pm$ ({nn[0]})", rf"$K^\pm$ ({nn[1]})", rf"$p, \bar p$ ({nn[2]})"])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 1.12)
        ax.text(0.03, 0.96, F.PT_NAME[pt], transform=ax.transAxes, ha="left", va="top", fontsize=10.5)
        ax.set_xlabel("true species (particles)", loc="right", fontsize=12)
    axs[1].text(0.03, 0.05, "true strip position below no timing: with a precise\nposition a wrong strip hit fails the $\\chi^2$ cut (caption)",
                transform=axs[1].transAxes, fontsize=9.5, color="0.25", va="bottom")
    axs[0].set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    axs[0].legend(loc="lower left", fontsize=9, handletextpad=0.3)
    fig.text(0.5, -0.05, F.sample_label(S) + r"; $e^\pm$ and $\mu^\pm$ (116 particles) not shown; 95% bootstrap intervals", ha="center", va="bottom", fontsize=10)
    header(fig=fig, y=0.895, x0=0.125, x1=0.9)
    F.save(fig, "P2_1_eff_by_species")


def frontiers():
    S = "test"; ladder = ["S0", "S0_true_along", "S0_gate", "S2_50", "S3b", "S4", "S5"]
    LS = {"S0_true_along": (0, (4, 1.5))}
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 11.0), gridspec_kw={"hspace": 0.27, "wspace": 0.2, "top": 0.8, "bottom": 0.09})
    for ax, xk, pur, xl in ((axs[0, 0], "displaced_fake", "pur50", r"displaced fake rate (reco $|d_0|$ > 3 mm)"), (axs[0, 1], "fake", "pur50", "total fake rate"),
                            (axs[0, 2], "dup", "pur50", "duplicate rate"), (axs[1, 0], "displaced_fake", "pur75", r"displaced fake rate, purity $\geq$ 0.75")):
        ax.set_xscale("log")
        fl = F.zero_floor([x for c in ladder for x in F.panel_xs(F.ctl(S, c), xk, pur)])
        for c in ladder:
            F.draw_frontier(ax, F.ctl(S, c), xk, *STY[c], LAB[c], ls=LS.get(c, "-"), pur=pur, floor=fl)
        F.mark_floor(ax, fl)
        ax.set_xlabel(xl, loc="right", fontsize=12); ax.set_ylabel(rf"efficiency (purity $\geq$ {0.5 if pur == 'pur50' else 0.75:g})", loc="top")
    axs[0, 0].axvline(0.05, color="0.4", ls=":", lw=1.0)
    axs[0, 0].text(0.056, 0.03, "5%", color="0.4", fontsize=9.5, transform=axs[0, 0].get_xaxis_transform())
    h = [Line2D([], [], color=STY[c][0], ls=LS.get(c, "-"), lw=1.6, label=LAB[c]) for c in ladder]
    h += [Line2D([], [], marker="s", mfc="white", mec="k", ls="none", ms=8, label=F.PT_NAME["WP1"]), Line2D([], [], marker="D", mfc="white", mec="k", ls="none", ms=8, label=F.PT_NAME["WP2"]),
          Line2D([], [], marker="o", color="k", alpha=0.3, ls="none", ms=4, label=r"24 grid points (hits $\times$ $\chi^2$/ndf)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5125, 0.81), ncol=5, fontsize=10, columnspacing=1.4, handlelength=2.2)
    ax = axs[1, 1]; ax.set_xscale("log")
    kc = [(b, ls, b if k is None else f"{b}_k{k}") for b in ("S3b", "S4", "S5") for k, ls in ((None, "-"), ("4.0", "--"), ("5.0", ":"))]
    fl = F.zero_floor([x for _, _, c in kc for x in F.panel_xs(F.ctl(S, c), "displaced_fake", wps=False)])
    for b, ls, c in kc:
        F.draw_frontier(ax, F.ctl(S, c), "displaced_fake", *STY[b], None, ls=ls, wps=False, faint=False, floor=fl)
    F.mark_floor(ax, fl)
    ax.legend(handles=[Line2D([], [], color=STY[b][0], lw=1.4, label=LAB[b]) for b in ("S3b", "S4", "S5")]
              + [Line2D([], [], color="k", ls=ls, lw=1.4, label=rf"pair window {k}$\sigma$") for k, ls in ((3, "-"), (4, "--"), (5, ":"))], loc="lower right", fontsize=9.5)
    ax.set_xlabel(r"displaced fake rate (reco $|d_0|$ > 3 mm)", loc="right", fontsize=12); ax.set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    ax = axs[1, 2]; T = F.BODY["ttbar"]
    for c, o in T["controls"].items():
        col, mk = STY[c]
        for pt, mfc, fs in (("all", "none", "full"), ("WP1", col, "full"), ("WP1_pt_d0", col, "left")):
            f, e = F.trip(o[pt]["pur50"]["fake"]), F.trip(o[pt]["pur50"]["eff"])
            ax.errorbar(f[0], e[0], xerr=[[f[0] - f[1]], [f[2] - f[0]]], yerr=[[e[0] - e[1]], [e[2] - e[0]]], marker=mk, ms=7, mfc=mfc, mec=col, color=col, ls="none", lw=0.9, fillstyle=fs)
    a = T["acts_ckf"]["pt_gt1_absd0_lt3"]["pur50"]
    ax.plot(F.trip(a["fake"])[0], F.trip(a["eff"])[0], marker="*", ms=15, color="k", ls="none")
    h = [Line2D([], [], color=STY[c][0], marker=STY[c][1], ls="none", label=LAB[c]) for c in T["controls"]]
    h += [Line2D([], [], marker="o", mfc="none", mec="k", ls="none", label="all candidates"), Line2D([], [], marker="o", color="k", ls="none", label="WP1"),
          Line2D([], [], marker="o", color="k", fillstyle="left", ls="none", label=r"WP1, $p_T$ > 1 GeV, $|d_0|$ < 3 mm"),
          Line2D([], [], marker="*", color="k", ms=12, ls="none", label=r"released ACTS CKF tracks, same cuts")]
    ax.legend(handles=h, loc="lower left", fontsize=9.5)
    ax.text(0.03, 0.60, rf"$t\bar t$ + $\langle\mu\rangle$ = 200, {T['n_events']} events" + "\n" + r"charged, $p_T$ > 1 GeV, $|d_0|$ < 3 mm, $\geq$ 5 layers" + "\n" + "order relative to ACTS depends on this choice (caption)", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xlabel("total fake rate", loc="right", fontsize=12); ax.set_ylabel(r"prompt efficiency (purity $\geq$ 0.5)", loc="top")
    for ax in axs.flat:
        ax.set_ylim(0, 1.05)
    fig.text(0.5125, 0.012, F.sample_label(S) + r" (except $t\bar t$ panel). Lines: step envelopes of the 24 grid points, not continuous scans; a rate of exactly 0 is drawn on the dashed line",
             ha="center", va="bottom", fontsize=10)
    header(fig=fig, y=0.875, x0=0.125, x1=0.9)
    F.save(fig, "P2_2_frontiers")


def slow_llp():
    N = num("slow"); b4 = N["has_B4"]; B = F.BODY["slow"]["truth_bins"]
    ser = ["S0", "S0_gate", "G100_gate"] + (["G100_gate_up3ns", "G100_gate_up5ns"] if b4 else []) + ["S3b", "S4", "S5"]
    sty = {**STY, "G100_gate_up3ns": (P10[6], "p"), "G100_gate_up5ns": (P10[5], "H")}
    lab = {**LAB, "G100_gate": "100 ps gate, upper edge +2.3 ns", "G100_gate_up3ns": "100 ps gate, upper edge +3.3 ns *", "G100_gate_up5ns": "100 ps gate, upper edge +5.3 ns *"}
    fine = ("< 0.25", "0.25–0.5", "0.5–1", "1–2")
    fig, axs = plt.subplots(1, 3, figsize=(18.5, 6.0), gridspec_kw={"wspace": 0.16, "width_ratios": [1.12, 1.12, 0.9], "top": 0.76})
    for ax, w in zip(axs, ("all", "WP2")):
        for k, c in enumerate(ser):
            col, mk = sty[c]; dx = (k - (len(ser) - 1) / 2) * 0.1; pts = []
            for i in range(4):          # finer bins below 2 ns: published bins (production scenarios only)
                key = f"{c}|full-LRT"
                if key in B:
                    pts.append((i, F.trip(B[key][w]["delay_first_hit_ns"][i]["eff"]), None))
            for i, b in ((4, ">= 2 ns"), (5.6, ">= 1 ns")):
                e = N["bins"][b]["eff"][c][w]; pts.append((i, (e["eff"], *e["boot"]), e))
            if f"{c}|full-LRT" not in B:
                for i, b in enumerate(("< 0.25 ns", "0.25-0.5 ns", "0.5-1 ns", "1-2 ns")):
                    e = N["bins"][b]["eff"][c][w]; pts.append((i, (e["eff"], *e["boot"]), e))
            for i, v, e in pts:
                zero = e is not None and e["k"] == 0
                lo, hi = (0.0, e["cp"][1]) if zero else v[1:]
                ax.errorbar(i + dx, v[0], yerr=[[max(v[0] - lo, 0)], [max(hi - v[0], 0)]], color=col, marker=mk, ms=8 if zero else 6, mfc="white" if zero else col, mew=1.6 if zero else 1.0,
                            ls="none", lw=1.0, zorder=5 if zero else 3, clip_on=False)
        n2, n1 = N["bins"][">= 2 ns"], N["bins"][">= 1 ns"]; nn = [r["n"] for r in B["S0|full-LRT"][w]["delay_first_hit_ns"]]
        ax.set_xticks([0, 1, 2, 3, 4, 5.6], [f"{t}\n({n})" for t, n in zip(fine, nn)] + [rf"$\geq$ 2" + f"\n({n2['n']}; {n2['windows']} events)", rf"all $\geq$ 1" + f"\n({n1['n']}; {n1['windows']} events)"], fontsize=10)
        ax.axvline(4.8, color="0.6", lw=0.8); ax.axhline(0, color="0.75", lw=0.6, zorder=0)
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_xlim(-0.55, 6.3); ax.set_ylim(-0.04, 1.1)
        ax.set_xlabel("arrival delay of the first hit relative to the\nnominal bunch crossing [ns] (particles)", loc="right", fontsize=11.5)
        ax.text(0.03, 0.965, F.PT_NAME[w], transform=ax.transAxes, ha="left", va="top", fontsize=11)
    axs[0].set_ylabel(r"efficiency (purity $\geq$ 0.5)", loc="top")
    ax = axs[2]; gs = [c for c in ("G100_gate", "G100_gate_up3ns", "G100_gate_up5ns", "S3b", "S4", "S5") if c in ser]; T = num("test")
    KEY = (("all", "o", "black", "all candidates"), ("WP2", "s", P10[0], "WP2"), ("frontier5", "^", P10[2], r"displaced fake $\leq$ 5%"))
    for i, (w, mk, col, _) in enumerate(KEY):
        for k, c in enumerate(gs):
            for src, mfc, dy in ((N["pairs"], col, 0.0), (T["pairs"], "white", 0.1)):
                v = src.get(f"{c} - S0_gate")
                if v:
                    v = v[w]; ax.errorbar(100 * v[0], k + (i - 1) * 0.27 + dy, xerr=[[100 * (v[0] - v[1])], [100 * (v[2] - v[0])]], marker=mk, ms=6, color=col, mfc=mfc, ls="none", lw=1.0)
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    short = {"G100_gate": "100 ps gate\n+2.3 ns", "G100_gate_up3ns": "100 ps gate\n+3.3 ns *", "G100_gate_up5ns": "100 ps gate\n+5.3 ns *", "S3b": "pixels 50 ps\n+ strips 1 ns", "S4": "100 ps\neverywhere", "S5": "30 ps\neverywhere"}
    ax.set_yticks(range(len(gs)), [short[c] for c in gs], fontsize=10); ax.yaxis.tick_right(); ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_ylim(len(gs) - 0.35, -0.65); ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("efficiency minus time gate only [pp], paired", loc="right", fontsize=11.5)
    ax.legend(handles=[Line2D([], [], marker=m, color=c, ls="none", label=t) for _, m, c, t in KEY] + [Line2D([], [], marker="o", color="0.3", ls="none", label="slow LLP"),
              Line2D([], [], marker="o", mfc="white", mec="0.3", ls="none", label=r"main $H\to ss$ sample")], loc="upper right", fontsize=9.5)
    fig.legend(handles=[Line2D([], [], color=sty[c][0], marker=sty[c][1], ls="none", ms=7, label=lab[c]) for c in ser], loc="lower center", bbox_to_anchor=(0.5125, 0.775), ncol=4, fontsize=10.5, columnspacing=1.6)
    fig.text(0.5125, -0.13, F.sample_label("slow") + r"; bars: 95% event-level bootstrap; open marker: 0 found, bar up to the Clopper–Pearson 95% limit" + (" (0.128 for 0 of 27)\n* gate upper edges added after the freeze (exploratory)" if b4 else " (0.128 for 0 of 27)"),
             ha="center", va="bottom", fontsize=10)
    header(fig=fig, y=0.9, x0=0.125, x1=0.9)
    F.save(fig, "P2_3_slow_llp")


def counts_cpu():
    S = "test"; cs = F.LADDER4; T = F.TIMING["controls"]; x = np.arange(len(cs)); W = POL.parent / "phase2_exploratory/b2_cpu_seconds/b2_summary.json"
    B2 = json.loads(W.read_text()) if W.exists() else None
    fig = plt.figure(figsize=(14.0, 17.0 if B2 else 12.5))
    top = fig.add_gridspec(3, 1, hspace=0.07, left=0.08, right=0.985, top=0.965, bottom=0.36 if B2 else 0.07)
    axs = [fig.add_subplot(top[0])]; axs += [fig.add_subplot(top[i], sharex=axs[0]) for i in (1, 2)]
    ax = axs[0]
    for q, lab, col, mk in (("n_triplets", "triplets", P10[0], "o"), ("n_candidates", "candidates before ambiguity resolution", P10[1], "s"), ("n_kept", "kept candidates", P10[2], "D")):
        ax.plot(x, [F.ctl(S, c)["counts_per_window_mean"][q] for c in cs], marker=mk, color=col, ls="none", ms=7, label=lab)
    ax.set_yscale("log"); ax.set_ylabel("count per window (mean)", loc="top"); lo, hi = ax.get_ylim(); ax.set_ylim(lo / 6, hi * 8)
    ax.legend(loc="upper right", ncol=3, fontsize=10); ax.text(0.01, 0.04, F.sample_label(S) + ", full detector", transform=ax.transAxes, fontsize=10)
    ax = axs[1]; bot = np.zeros(len(cs))
    for q, lab, col in (("emit", "triplet emission", P10[0]), ("chain+ambiguity", "cellular automaton + ambiguity resolution", P10[1])):
        v = np.array([T[c]["s_per_window_mean"][q] for c in cs]); ax.bar(x, v, 0.62, bottom=bot, color=col, label=lab); bot += v
    ax.set_ylabel("wall time per window [s]", loc="top"); ax.set_ylim(0, bot.max() * 1.25); ax.legend(loc="upper right", fontsize=10)
    ax.text(0.99, 0.70, f"wall time (16-thread emit, ~1-thread CA, P-core)\none x86-64 host, {len(F.TIMING['windows'])} windows, one scenario per process\nspace points, fit: < 0.2 s, not visible", transform=ax.transAxes, fontsize=10, ha="right", va="top")
    ax = axs[2]
    for ref, mk, col, off in (("S0", "o", P10[8], -0.15), ("S0_gate", "s", "black", 0.15)):
        for q, mfc, d in (("total", col, 0.0), ("n_kept", "white", 0.07)):
            v = np.array([F.trip(T[c].get(f"multiple_X_over_{ref}", {}).get(q)) for c in cs])
            ax.errorbar(x + off + d, v[:, 0], yerr=F.yerr(*v.T), marker=mk, color=col, mfc=mfc, ls="none", ms=6, lw=1.0, label=f"{'wall time' if q == 'total' else 'kept candidates'} / {LAB[ref]}")
    ax.axhline(1, color="0.4", ls="--", lw=0.8); ax.set_yscale("log"); ax.set_ylabel("ratio to baseline", loc="top"); ax.set_ylim(0.09, 5)
    ax.set_yticks([0.1, 0.2, 0.3, 0.5, 1, 2, 3], ["0.1", "0.2", "0.3", "0.5", "1", "2", "3"]); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.legend(loc="lower left", fontsize=10, ncol=2)
    ax.set_xticks(x, [F.SHORT[c] for c in cs], fontsize=10); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_xlim(-0.6, len(cs) - 0.4)
    for a in axs[:2]:
        a.tick_params(axis="x", which="both", labelbottom=False)
    if B2:
        low = fig.add_gridspec(1, 2, wspace=0.16, left=0.08, right=0.985, top=0.30, bottom=0.075); c2 = B2["controls_order"]; y = np.arange(len(c2)); C = B2["controls"]
        ax = fig.add_subplot(low[0]); bot = np.zeros(len(c2))
        for q, lab, col in (("emit", "triplet emission", P10[0]), ("chain+finish", "cellular automaton + ambiguity + fit", P10[1])):
            v = np.array([C[c]["t1"]["cpu_stage_mean"][q] for c in c2]); ax.bar(y, v, 0.62, bottom=bot, color=col, label=lab); bot += v
        ax.set_ylabel("CPU time per window [CPU s]", loc="top"); ax.set_ylim(0, bot.max() * 1.45); ax.legend(loc="upper right", fontsize=10)
        ax.text(0.02, 0.96, "single thread,\nP-core, 10 windows *", transform=ax.transAxes, va="top", fontsize=10)
        ax2 = fig.add_subplot(low[1])
        for k, (key, lab, mk, col) in enumerate((("wall16_published", "wall time, 16 threads", "o", P10[8]), ("cpu16", "CPU time, 16 threads *", "^", P10[4]), ("cpu1", "CPU time, single thread *", "D", P10[2]))):
            v = np.array([C[c]["S0_over_X"][key] for c in c2]); ax2.errorbar(y + (k - 1) * 0.17, v[:, 0], yerr=F.yerr(*v.T), marker=mk, color=col, ls="none", ms=7, lw=1.0, label=lab)
        ax2.set_yscale("log"); ax2.set_ylim(0.8, 25); ax2.set_yticks([1, 2, 3, 5, 10, 20], ["1", "2", "3", "5", "10", "20"]); ax2.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax2.axhline(1, color="0.4", ls="--", lw=0.8); ax2.set_ylabel("no timing / scenario", loc="top"); ax2.legend(loc="upper left", fontsize=10)
        for a in (ax, ax2):
            a.set_xticks(y, [F.SHORT[c] for c in c2], fontsize=9.5); a.xaxis.set_minor_locator(mpl.ticker.NullLocator()); a.set_xlim(-0.6, len(c2) - 0.4)
        fig.text(0.53, 0.018, "* measured after the freeze (exploratory); intervals: 95% bootstrap over the 10 windows, one host only", ha="center", fontsize=10)
    header(ax=axs[0])
    F.save(fig, "P2_4_counts_cpu")


ALL = {"d0": d0_rprod, "species": species, "frontiers": frontiers, "slow": slow_llp, "cpu": counts_cpu}
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n]()
