"""Render the numerical tables added to the manuscript from the revision summary."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "outputs/phase2_exploratory/plan_b/plan_b_numbers.json"
LABELS = {
    "S0": "no timing", "S0_gate": "time gate", "S3b": "50 ps + 1 ns",
    "S3b_gate": "50 ps + 1 ns + gate", "P50_gate": "50 ps pairs + gate",
    "G100_gate": "100 ps gate", "S4": "100 ps everywhere",
    "G100_gate_pairs": "100 ps gate + pairs", "S5_center": "30 ps, 1D strips",
}
MATRIX = ("S0", "G100_gate", "S4", "G100_gate_pairs")
LOCAL = ("S0", "S0_gate", "S3b", "G100_gate", "S4", "G100_gate_pairs", "S5_center")


def label(c):
    return r"\scn{" + LABELS[c] + "}"


def pct(v, n=1):
    return f"{v * 100:.{n}f}"


def tex_table(name, caption, specs, heading, rows):
    return "\n".join([
        r"\begin{table}[!htbp]", r"\centering", r"\caption{" + caption + "}",
        r"\label{tab:" + name + "}", r"\tablesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{" + specs + "}", r"\toprule",
        " & ".join(heading) + r" \\", r"\midrule",
        *(" & ".join(map(str, row)) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def tables(data=None):
    d = json.loads(SOURCE.read_text(encoding="utf-8")) if data is None else data
    t, out = d["tracks"], {}

    def add(name, caption, specs, heading, rows):
        out[name] = tex_table(name, caption, specs, heading, rows)

    add("local-global", "Post-hoc evaluation at the global 24-point selections of table~\\ref{tab:main}, with the exploratory combined control. The local fake denominator uses reconstructed displacement. The signal counts use true displacement and allow a match outside the bin. The mean and 95th percentile count local fakes per window. The last two columns give the two selections for the high-displacement bin.", "lrrrrrrr",
        (r"Scenario", r"Global eff. [\%]", r"$30$--$300$ found", r"Local fakes/total", r"Fake [\%]", r"Mean / p95", r"$100$--$300$", r"WP2"),
        [(label(c), pct(t["global"][c]["0.50"]["24"]["eff"]), f"{r['found']}/{r['den']}",
          f"{r['fake']}/{r['candidates']}", pct(r["fake_rate"]), f"{r['fake_mean']:.2f} / {r['fake_p95']:.0f}",
          f"{r['high_found']}/{r['high_den']}", f"{rs['WP2']['high_found']}/{r['high_den']}")
         for c in LOCAL for rs in [t["at_global"][c]] for r in [rs["24"]]])
    add("local-frontier", "Post-hoc 30--300~mm frontier with an empirical local fake-rate ceiling of 5\\%. A signal match must be in the bin in both truth and reconstruction. The combined control is post-freeze exploratory. The fine-grid fake rate for 100~ps pairs rounds to the ceiling.", "lrrrrrr",
        ("Scenario", "24-point cut", "Found", r"Eff. [\%]", r"Fake [\%]", r"480 eff. [\%]", r"480 fake [\%]"),
        [(label(c), f"({r['point'][0]}, {r['point'][1]:g})", f"{r['found']}/{r['den']}", pct(r["eff"]),
          pct(r["fake_rate"]), pct(f["eff"]), pct(f["fake_rate"], 2))
         for c in LOCAL for a in [t["local"][c]] for r,f in [(a["24"],a["480"])]])
    add("matrix100", "Global and local efficiency [\\%] for the timing-strategy comparison at uniform 100~ps. The 5\\% ceilings are evaluated on the same windows used to select the cut. The gate-plus-pairs runs are post-freeze exploratory.", "lrrrrr",
        ("Scenario", "Global 24", "Global 480", "Local 24", "Local 480", "Global WP2"),
        [(label(c), *(pct(g[k]["eff"]) for k in ("24","480")), *(pct(l[k]["eff"]) for k in ("24","480")), pct(g["WP2"]["eff"]))
         for c in MATRIX for g,l in [(t["global"][c]["0.50"],t["local"][c])]])
    add("purity-grid", "Global efficiency [\\%] at the empirical 5\\% displaced fake-rate ceiling, under two matching purities and two grids. This is a post-hoc comparison, including the exploratory gate-plus-pairs control.", "lrrrr",
        ("Scenario", "0.50 / 24", "0.75 / 24", "0.50 / 480", "0.75 / 480"),
        [(label(c), *(pct(t["global"][c][q][g]["eff"]) for g in ("24","480") for q in ("0.50","0.75")))
         for c in LABELS if c != "S5_center"])
    add("heldout", "Post-hoc swapped-fold evaluation at purity 0.50 on the 480-point grid. Each split reports pooled efficiency, actual displaced fake rate and displaced fakes per evaluation window. The last column is the fraction of whole-window bootstrap resamples above 5\\% at the fixed full-sample selection. It measures sample stability.", "lccc",
        ("Scenario", r"Odd/even [\%, \%, count]", r"Contiguous [\%, \%, count]", r"$\Pr_{\rm boot}$"),
        [(label(c), *(f"{pct(f['eff'],2)} / {pct(f['fake_rate'],2)} / {f['fake_mean']:.2f}" for f in
                       (r["heldout"][s]["pooled"] for s in ("parity","contiguous"))), f"{r['pr_boot_fake_gt_5']:.3f}")
         for c in LABELS if c != "S5_center" for r in [t["global"][c]["0.50"]["480"]]])
    add("track-robust", "Post-hoc track-level robustness from the frozen production. Each cell gives nominal, untreated and treated counts out of 1\\,408. Treatment uses the known offset width or perfect tail flags. The frontier uses the original 24-point grid and global 5\\% ceiling.", "lrr",
        ("Timing degradation", "WP2 found", "Frontier found"),
        [(lbl, *(" / ".join(str(v[k]["found"]) for v in d["robustness"][name].values() if isinstance(v,dict)) for k in ("WP2","24")))
         for name,lbl in (("hybrid_fivefold",r"Hybrid, $5\sigma_t$ tail"),
                          ("ideal_30ps_offset","30 ps truth reference, 50 ps offsets"),
                          ("ideal_30ps_tail","30 ps truth reference, 500 ps tail"))])
    add("residual", "Residual-hit subset. The denominator is 1\\,125 particles. The frontier is independently selected with the original grid and an empirical global 5\\% ceiling. The combined control is post-freeze exploratory.", "lrrrr",
        ("Scenario",r"Frontier eff. [\%]",r"Frontier fake [\%]",r"WP2 eff. [\%]",r"WP2 fake [\%]"),
        [(label(c),pct(v["24"]["eff"]),pct(v["24"]["fake_rate"],2),pct(v["WP2"]["eff"]),pct(v["WP2"]["fake_rate"],2))
         for c,v in d["residual"].items()])
    names = {"nearest":"Closest", "earliest":"Earliest"}
    add("slow-order", "Slow-sample sensitivity to hit order at WP2. Counts use the stated sample denominator. The first ordering is the frozen definition, time ordering is post-hoc, and the combined gate and pairs runs are post-freeze exploratory.", "llrrrrrr",
        ("Hit order","Residual [ns]","Particles","Windows","No timing","Gate","Pairs","Gate + pairs"),
        [(names[o],b.replace("–","--").replace("≥",r"$\geq$ ").replace(" ns",""),r["den"],r["windows"],
          *(r["WP2"]["found"][c] for c in MATRIX)) for o in names for b,r in d["slow"][o].items()])
    add("oot-closure", "Post-freeze exploratory closure over the same 30 test windows. Efficiencies [\\%] use the global 24-point empirical 5\\% ceiling. Triplets are in millions per window before track finding.", "lrrrrrr",
        ("Scenario","Single eff.","Separate eff.","Own eff.","Single trip.","Separate trip.","Own trip."),
        [(label(c),*(pct(r["global"]["eff"]) for r in rows),*(f"{r['mean_triplets']/1e6:.2f}" for r in rows))
         for c in ("S0","S0_gate","G100_gate","S4","G100_gate_pairs")
         for rows in [[d["overlay"]["measurements"][m]["tracks"][c] for m in ("single","multi","own")]]])
    return out
